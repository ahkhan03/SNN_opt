# Qualified kernel source hash

`qualified_kernel_source_sha256` is the SHA-256 of an ordered framing of four
files, not a Git commit hash and not the hash of any one file. The file set and
order are:

1. `dt.h`
2. `v09_abi.hpp`
3. `v09c_decay.hpp`
4. `snn_qp_v09c_kernel.cpp`

For each file, in that order, the command hashes the UTF-8 basename, a zero
byte, the exact file bytes, and another zero byte. Run from the worktree root:

```
python3 - "$PWD" <<'PY'
from pathlib import Path
import hashlib
import sys

root = Path(sys.argv[1]) / "fpga/kv260_v09c_block/src"
h = hashlib.sha256()
for name in ["dt.h", "v09_abi.hpp", "v09c_decay.hpp",
             "snn_qp_v09c_kernel.cpp"]:
    path = root / name
    h.update(name.encode())
    h.update(b"\0")
    h.update(path.read_bytes())
    h.update(b"\0")
print(h.hexdigest())
PY
```

Expected output for this qualification:

```
b275e3bdec946ca782b7ac1fb57f494f7490487dc7727f0c6fa4c5cf1e24071b
```

The qualified source is commit `e89d6f9` with no working-tree changes (the
bitstream was built from a pre-publication commit whose tree is
byte-identical; the framed hash above is the binding identity). The
board app suffix `bc1149dc74a2` is the leading twelve hex digits of the
SHA-256 of `snn_qp_v09c_kernel.cpp` alone
(`bc1149dc74a28ee9052f31807c57babd2c44395bbed25e8690719b7737fb104d`).
