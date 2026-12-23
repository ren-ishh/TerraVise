"""Check all ten browser scores against the original PyTorch network on held-out tiles."""

import argparse
import json
import subprocess
from pathlib import Path

import torch
from train_mobile import LABELS, dataset, network, predict

ROOT = Path(__file__).resolve().parents[1]

JS = """
import { readFileSync } from "node:fs"
import { predict } from "./preview/inference.js"
const config=JSON.parse(readFileSync("artifacts/mobile/eurosat.json"))
const weights=new Float32Array(readFileSync("artifacts/mobile/eurosat.bin").buffer)
const pixels=readFileSync(0), output=[], size=64*64*3
for(let i=0;i<pixels.length;i+=size){
    const scores=predict(pixels.subarray(i,i+size),config,weights)
    output.push(config.labels.map(label=>scores.find(v=>v.label===label).score))
}
console.log(JSON.stringify(output))
"""


def check(folder):
    model_dir = ROOT / "artifacts/mobile"
    config = json.loads((model_dir / "eurosat.json").read_text())
    assert config["labels"] == LABELS
    model = network()
    model.load_state_dict(torch.load(model_dir / "best.pt", weights_only=True))
    x, y = dataset(folder, "test")
    samples = x[torch.cat([torch.where(y == i)[0][:10] for i in range(10)])]
    expected = (predict(model, samples) / config["temperature"]).softmax(1)
    raw = subprocess.check_output(
        ["node", "--input-type=module", "-e", JS],
        cwd=ROOT,
        input=samples.permute(0, 2, 3, 1).numpy().tobytes(),
    )
    browser = torch.tensor(json.loads(raw))
    torch.testing.assert_close(expected, browser, rtol=0, atol=1e-5)
    assert torch.equal(expected.argmax(1), browser.argmax(1))
    print(
        f"{len(samples)} browser predictions match. Maximum score difference {float((expected - browser).abs().max()):.2g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
