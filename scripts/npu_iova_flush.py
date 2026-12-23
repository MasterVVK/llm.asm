#!/usr/bin/env python3
"""
Frees device addresses of the RK3588's NPU that the kernel still holds for
programs that have ended, when the next one fails with

  RKNPU: failed to allocate IOVA: -12

The kernel keeps the addresses of freed buffers of up to 128 KiB in caches,
one per CPU (drivers/iommu/iova.c), and there they cut the 4 GiB of an IOMMU
domain. A large buffer with RKNPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT takes its
addresses past those caches and does not empty them. One without the flag
does: 2 GiB fit only at 0x80000000, so with anything cached above that the
first try fails, the kernel empties all the caches and tries once more.

One buffer is created and freed, no job runs (driver rknpu 0.9.8, Linux 6.1).
It holds 2 GiB of memory for about two seconds. No other program should use
the NPU meanwhile.

  sudo python3 scripts/npu_iova_flush.py [--domain 0]

Exit: 0 done; 1 not created, so something that still exists has addresses
there (a program, or a leak that only a restart clears); 2 not tried.
"""
import argparse
import ctypes
import errno
import fcntl
import os
import struct
import sys

SIZE = 2 << 30
FLAGS = 0x01 | 0x10         # RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_IOMMU
DRM_IOCTL_VERSION = 0xC0406400
MEM_CREATE = 0xC0306442     # struct rknpu_mem_create, 48 bytes
MEM_DESTROY = 0xC0106444    # struct rknpu_mem_destroy, 16 bytes


def npu_open():
    """The render node of the driver rknpu, or None."""
    for n in range(128, 192):
        try:
            fd = os.open(f"/dev/dri/renderD{n}", os.O_RDWR | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        except OSError as e:
            print(f"/dev/dri/renderD{n}: {e.strerror}")
            continue
        name = ctypes.create_string_buffer(32)
        v = bytearray(struct.pack("<4i6Q", 0, 0, 0, 0, 31,
                                  ctypes.addressof(name), 0, 0, 0, 0))
        try:
            fcntl.ioctl(fd, DRM_IOCTL_VERSION, v, True)
        except OSError:
            name.value = b""
        if name.value == b"rknpu":
            print("/dev/dri/renderD%d: rknpu %d.%d.%d" %
                  (n, *struct.unpack_from("<3i", v)))
            return fd
        os.close(fd)
    return None


def main():
    ap = argparse.ArgumentParser(
        description="free device addresses of the RK3588's NPU that the "
                    "kernel holds for programs that have ended")
    ap.add_argument("--domain", type=int, default=0, choices=range(16),
                    help="IOMMU domain (default 0)")
    dom = ap.parse_args().domain
    with open("/proc/meminfo") as f:
        kb = {x.split(":")[0]: int(x.split()[1]) for x in f}
    if kb["MemAvailable"] < 4 << 20:
        print("less than 4 GiB of memory available: not tried")
        return 2
    fd = npu_open()
    if fd is None:
        print("no render node of the driver rknpu: not tried")
        return 2
    # handle, flags, size, obj_addr, dma_addr, sram_size, domain, core_mask
    b = bytearray(struct.pack("<2I4QiI", 0, FLAGS, SIZE, 0, 0, 0, dom, 0))
    try:
        fcntl.ioctl(fd, MEM_CREATE, b, True)
    except OSError as e:
        print(f"2 GiB in domain {dom}: {errno.errorcode[e.errno]}. The "
              "caches are empty, but addresses in the upper half are taken")
        return 1
    handle, _, _, obj, dma = struct.unpack_from("<2I3Q", b)
    print(f"2 GiB in domain {dom}: device address {dma:#x}, freed again")
    fcntl.ioctl(fd, MEM_DESTROY, bytearray(struct.pack("<2IQ", handle, 0,
                                                       obj)), True)
    os.close(fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
