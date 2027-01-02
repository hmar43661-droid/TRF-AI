"""Puts a signing block made elsewhere into the exact APK it was made for. Holds no key."""
import struct, sys
apk, blockfile, out = sys.argv[1:4]
d = open(apk, 'rb').read()
block = open(blockfile, 'rb').read()
e = d.rfind(b'PK\x05\x06')
cd = struct.unpack_from('<I', d, e + 16)[0]
start = cd
if d[cd - 16:cd] == b'APK Sig Block 42':
    start = cd - struct.unpack_from('<Q', d, cd - 24)[0] - 8
eocd = bytearray(d[e:])
struct.pack_into('<I', eocd, 16, start + len(block))
open(out, 'wb').write(d[:start] + block + d[cd:e] + bytes(eocd))
