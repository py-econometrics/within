"""Runs a command on a pseudo-terminal of 100 columns and prints what its bars showed over time:
terminal.py <command ...>."""

import fcntl
import os
import pty
import re
import struct
import sys
import termios

pid, fd = pty.fork()
if pid == 0:
    size = struct.pack("HHHH", 40, 100, 0, 0)
    fcntl.ioctl(2, termios.TIOCSWINSZ, size)
    os.execvp(sys.argv[1], sys.argv[1:])
raw = b""
while True:
    try:
        chunk = os.read(fd, 65536)
    except OSError:
        break
    if not chunk:
        break
    raw += chunk
os.waitpid(pid, 0)
text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw.decode(errors="replace"))
last = None
for line in re.split(r"[\r\n]+", text):
    line = line.rstrip()
    if line and line != last:
        print(line)
        last = line
