"""Extract original image blocks from the approved Figure 4 PDF."""
from pathlib import Path
from pypdf import PdfReader
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(r'C:\Users\22741\AppData\Local\Temp\Figure_biological_interpretation_full_v26_reference_layout (1).pdf')
OUT=ROOT/'outputs/Figures_1_4_editable_PPTX/_build/figure4_originals'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reader=PdfReader(SOURCE)
    assert len(reader.pages)==1
    labels={'I1':'A','I2':'B','I3':'C','I4':'D','I5':'E'}
    records={}
    for image in reader.pages[0].images:
        label=labels[image.name.split('.')[0]]
        target=OUT/f'{label}.png'
        image.image.convert('RGB').save(target)
        records[label]={'path':str(target),'source_pdf':str(SOURCE),
                        'pdf_image':image.name,'size':image.image.size}
    assert set(records)==set('ABCDE')
    (OUT/'extraction.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'images':records},indent=2),encoding='utf-8')
    print('Extracted five original Figure 4 blocks',flush=True)


if __name__=='__main__':main()
