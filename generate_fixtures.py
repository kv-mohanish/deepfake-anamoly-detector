"""Generate synthetic geometric images for reproducible pipeline QA."""
import argparse
import csv
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFilter

def generate(output):
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for split_idx,split in enumerate(("calibration","test")):
        for label in (0,1):
            for i in range(3):
                rng=random.Random(split_idx*1000+label*100+i)
                image=Image.new("RGB",(224,224),tuple(rng.randrange(20,100) for _ in range(3)))
                draw=ImageDraw.Draw(image)
                for _ in range(12):
                    x,y=rng.randrange(0,185),rng.randrange(0,185)
                    draw.ellipse((x,y,x+30,y+30),fill=tuple(rng.randrange(80,230) for _ in range(3)))
                if label:
                    box=image.crop((0,0,112,112)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    image.paste(box,(112,112))
                    image=image.filter(ImageFilter.GaussianBlur(radius=2))
                name=f"{split}_{label}_{i}.png"
                image.save(output/name)
                rows.append({"path":name,"label":label,"split":split})
    path=output/"manifest.csv"
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["path","label","split"])
        writer.writeheader(); writer.writerows(rows)
    return path

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("fixtures"))
    print(generate(parser.parse_args().output))
