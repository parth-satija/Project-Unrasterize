"""LPIPS (AlexNet) for the GUI benchmark. Usage: lpips_eval.py <file>
The file is a sequence of records: u32 res, pred RGB8 [res*res*3], ground truth RGB8 [res*res*3]. Prints one JSON line."""
import json
import struct
import sys


def main():
    import numpy as np
    import torch
    import torch.nn.functional as F
    import lpips

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    values = []
    with open(sys.argv[1], "rb") as f, torch.no_grad():
        while head := f.read(4):
            r = struct.unpack("<I", head)[0]
            pair = []
            for _ in range(2):
                a = np.frombuffer(f.read(r * r * 3), np.uint8).reshape(r, r, 3).copy()
                t = torch.from_numpy(a).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1.0
                if r < 64:  # AlexNet needs a minimum input size
                    t = F.interpolate(t, size=64, mode="bilinear", align_corners=False)
                pair.append(t)
            values.append(float(net(*pair)))
    print(json.dumps({"ok": True, "values": values}))


try:
    main()
except Exception as e:  # reported in the GUI
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e} (LPIPS needs: pip install lpips)"}))
