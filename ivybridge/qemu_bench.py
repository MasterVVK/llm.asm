"""Boot the bare-metal OS under KVM and run /bench 4 times, each after 1 s at the prompt; print the
prefill and decode tok/s. usage: qemu_bench.py build/asm-llm-os.elf <model> <vcpus> [kernel options]"""
import os, re, select, subprocess, sys, time
elf, model, smp = sys.argv[1:4]
extra = ' '.join(sys.argv[4:])
cmd = ['qemu-system-x86_64', '-enable-kvm', '-cpu', 'host', '-m', '3G', '-smp', smp, '-no-reboot',
       '-kernel', elf, '-initrd', model, '-nographic',
       '-append', f'ctx=2048 max_tokens=48 print_tokens=1 raw=0 think=0 temp=0 topp=0.9 seed=42 single_turn=0 {extra}']
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
buf = b''
def pump(t):
    global buf
    end = time.time() + t
    while time.time() < end:
        if select.select([p.stdout], [], [], 0.05)[0]:
            c = os.read(p.stdout.fileno(), 65536)
            if not c: return
            buf += c
def wait(n, timeout=300):
    end = time.time() + timeout
    while buf.count(b'asm-llm> ') < n and time.time() < end: pump(0.05)
    return buf.count(b'asm-llm> ') >= n
ok = wait(1); n = 1
for i in range(4):
    pump(1.0); p.stdin.write(b'/bench\r'); p.stdin.flush(); n += 1; ok = wait(n) and ok
p.stdin.write(b'/halt\r'); p.stdin.flush(); time.sleep(1); p.kill()
text = buf.decode('utf-8', 'replace')
pf = re.findall(r'prefill: \d+ tok in [\d.]+ ms \(([\d.]+) tok/s', text)
dc = re.findall(r'decode : \d+ tok in [\d.]+ ms \(([\d.]+) tok/s', text)
print('ok' if ok else 'FAIL', 'prefill', ' '.join(pf), '| decode', ' '.join(dc))
