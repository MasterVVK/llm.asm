"""Boot the bare-metal OS under KVM (qemu-system-x86_64), run /bench twice and a two-turn chat,
print the hash of every PROMPT_TOKENS / GEN_TOKENS line and the prefill stats.
usage: qemu_check.py build/asm-llm-os.elf <model> <ctx> <vcpus> [kernel options, e.g. batch=1]"""
import hashlib, os, re, select, subprocess, sys, time
elf, model, ctx, smp = sys.argv[1:5]
extra = ' '.join(sys.argv[5:])
cmd = ['qemu-system-x86_64', '-enable-kvm', '-cpu', 'host', '-m', '3G', '-smp', smp, '-no-reboot',
       '-kernel', elf, '-initrd', model, '-nographic',
       '-append', f'ctx={ctx} max_tokens=48 print_tokens=1 raw=0 think=0 temp=0 topp=0.9 seed=42 single_turn=0 {extra}']
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
buf = b''
def wait(n, timeout=300):
    global buf
    end = time.time() + timeout
    while buf.count(b'asm-llm> ') < n and time.time() < end:
        if select.select([p.stdout], [], [], 0.5)[0]:
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                break
            buf += chunk
    return buf.count(b'asm-llm> ') >= n
ok = wait(1)
steps = [b'/bench', b'/bench', b'/clear', b'What is a CPU cache? Answer in one sentence.',
         b'Now list 3 numbers such as 12345 and 678,   with spaces.']
for i, line in enumerate(steps, 2):
    p.stdin.write(line + b'\r'); p.stdin.flush()
    ok = wait(i) and ok
p.stdin.write(b'/halt\r'); p.stdin.flush()
time.sleep(2); p.kill()
text = buf.decode('utf-8', 'replace')
print('all steps answered:', ok)
for k, ids in re.findall(r'(PROMPT_TOKENS|GEN_TOKENS):([0-9,]+)', text):
    print(k, len(ids.split(',')), hashlib.sha256(ids.encode()).hexdigest()[:16])
for line in re.findall(r'\[asm-llm-os\] prefill:[^\r\n]*', text):
    print(line)
