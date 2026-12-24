"""Check Python and browser alignment on the same decoded pixels. Run from repo root."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.tools.alignment import aligned_difference

JS = """
import { readFileSync } from "node:fs";
import { alignedDifference } from "./preview/alignment.js";
const [width,height] = process.argv.slice(1).map(Number);
const size=width*height*4;
const raw=readFileSync(0);
function raster(pixels){
  return {width,height,canvas:{width,height},ctx:{
    getImageData(x,y,w,h){
      const data=new Uint8ClampedArray(w*h*4);
      for(let i=0;i<h;i++){
        const start=((i+y)*width+x)*4;
        data.set(pixels.subarray(start,start+4*w),i*w*4);
      }
      return {data};
    },
    putImageData(){}
  }};
}
const result=alignedDifference(raster(raw.subarray(0,size)),raster(raw.subarray(size)));
console.log(JSON.stringify(result.alignment||null));
"""


def check(a, b):
    expected = aligned_difference(a, b, {}).get("alignment")
    raw = b"".join(im.convert("RGBA").tobytes() for im in (a, b))
    observed = json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", JS, *map(str, a.size)],
            input=raw,
            cwd=ROOT,
        )
    )
    assert observed == expected, (observed, expected)
    return expected


if __name__ == "__main__":
    rng = np.random.default_rng(412)
    a = rng.integers(0, 192, (160, 192, 3), dtype="uint8")
    for dx, dy in [(0, 0), (3, 1), (-10, -10), (9, -7), (-5, 2)]:
        b = np.roll(a, (dy, dx), axis=(0, 1))
        b[39:55, 78:94] = 255
        result = check(Image.fromarray(a), Image.fromarray(b))
        assert (result["dx"], result["dy"]) == (dx, dy)
        assert result["marked"] == 256
    for i in range(1, 4):
        images = [
            Image.open(ROOT / f"samples/change_pair/pair_{i:02}_{s}.png").convert("RGB")
            for s in ("before", "after")
        ]
        print(f"Pair {i}", check(*images) or "inconclusive")
    print("Python and JavaScript agreed on all eight pairs.")
