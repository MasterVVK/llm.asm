"""Boot the bare-metal OS under KVM; CPU time of QEMU while the OS waits at the prompt; reply time
of /help typed over COM1 and over the PS/2 keyboard (HMP sendkey) after a second at the prompt; /bench.
usage: qemu_idle.py build/asm-llm-os.elf <model> <vcpus> [kernel options]"""
import os, re, select, socket, subprocess, sys, time
elf, model, smp = sys.argv[1:4]
extra = ' '.join(sys.argv[4:])
cmd = ['qemu-system-x86_64', '-enable-kvm', '-cpu', 'host', '-m', '3G', '-smp', smp, '-no-reboot',
       '-kernel', elf, '-initrd', model, '-nographic', '-monitor', 'unix:/tmp/mon.sock,server,nowait',
       '-append', f'ctx=2048 max_tokens=48 print_tokens=1 raw=0 think=0 temp=0 topp=0.9 seed=42 single_turn=0 {extra}']
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
buf = b''
def pump(t):
    global buf
    end = time.time() + t
    while time.time() < end:
        if select.select([p.stdout], [], [], 0.01)[0]:
            c = os.read(p.stdout.fileno(), 65536)
            if not c: return
            buf += c
def wait(n, timeout=300):
    end = time.time() + timeout
    while buf.count(b'asm-llm> ') < n and time.time() < end: pump(0.005)
    return buf.count(b'asm-llm> ') >= n
def cpu():
    f = open(f'/proc/{p.pid}/stat').read().rsplit(')', 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf('SC_CLK_TCK')
def idle(label, secs=10):
    pump(2); c0, t0 = cpu(), time.time(); pump(secs); c1, t1 = cpu(), time.time()
    print(f'{label}: QEMU CPU {100 * (c1 - c0) / (t1 - t0):.1f}% of one core over {t1 - t0:.1f} s')
ok = wait(1); n = 1
idle('idle after boot')
mon = socket.socket(socket.AF_UNIX); mon.connect('/tmp/mon.sock'); time.sleep(0.3); mon.recv(65536)
for how in ['serial'] * 5 + ['ps2'] * 5:
    pump(1.0); t = time.time()
    if how == 'serial':
        p.stdin.write(b'/help\r'); p.stdin.flush()
    else:
        for k in ['slash', 'h', 'e', 'l', 'p', 'ret']:
            mon.send(f'sendkey {k}\n'.encode())
    n += 1; ok = wait(n, 10) and ok
    print(f'/help over {how}: prompt back in {1000 * (time.time() - t):.1f} ms')
for line in [b'/bench', b'/bench']:
    p.stdin.write(line + b'\r'); p.stdin.flush(); n += 1; ok = wait(n) and ok
idle('idle after /bench', 6)
p.stdin.write(b'/halt\r'); p.stdin.flush(); time.sleep(2); p.kill()
text = buf.decode('utf-8', 'replace')
print('all steps answered:', ok)
for l in re.findall(r'\[asm-llm-os\] (?:prefill|decode)[^\r\n]*', text): print(l)
