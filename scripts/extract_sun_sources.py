#!/usr/bin/env python3
"""Extract published source XLSX files without altering their values.

Usage: python scripts/extract_sun_sources.py FIG3.xlsx FIG4.xlsx
No copyright PDF or workbook is included in the public code archive.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
BASE = 'https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41563-024-01838-8/MediaObjects/'


def sheets(path):
    with zipfile.ZipFile(path) as archive:
        shared = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            shared = [''.join(node.itertext()) for node in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        relations = {n.attrib['Id']: n.attrib['Target'] for n in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        for sheet in workbook.find('m:sheets', NS):
            target = relations[sheet.attrib['{'+NS['r']+'}id']]
            target = target.lstrip('/') if target.startswith('/') else 'xl/'+target
            document = ET.fromstring(archive.read(target))
            cells = []
            for cell in document.findall('.//m:sheetData/m:row/m:c', NS):
                kind = cell.attrib.get('t', 'n')
                value = cell.find('m:v', NS)
                if kind == 'inlineStr':
                    text = ''.join(cell.find('m:is', NS).itertext())
                elif value is None:
                    text = ''
                elif kind == 's':
                    text = shared[int(value.text)]
                else:
                    text = value.text
                cells.append((cell.attrib['r'], kind, text))
            yield sheet.attrib['name'], cells


def write_csv(path, header, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure3', type=Path)
    parser.add_argument('figure4', type=Path)
    args = parser.parse_args()
    output = ROOT/'data/sun2024'
    output.mkdir(exist_ok=True)
    metadata = {'doi': '10.1038/s41563-024-01838-8', 'sources': [],
                'notes': ['Raw cells preserve original numeric text and original sheet names.',
                          'Figure 4a ICISS conversion length is multiplied by 5 in the source workbook.',
                          'Mobility Para/Perp headers in source Figure 4a disagree with the order of Supplementary Table I.',
                          'ISHE inverse times in source Figure 4b imply 150 and 60 ps for S-B and R-D; Table III gives 140 +/- 10 and 70 +/- 10 ps.',
                          'Conversion length and angle are not transmitted carrier spin polarization.']}
    for number, path, object_number in ((3, args.figure3, 4), (4, args.figure4, 5)):
        extracted = list(sheets(path))
        rows = [(name, *cell) for name, cells in extracted for cell in cells]
        write_csv(output/f'figure{number}_raw_cells.csv', ['sheet', 'cell', 'cell_type', 'original_value'], rows)
        metadata['sources'].append({'figure': number, 'url': BASE+f'41563_2024_1838_MOESM{object_number}_ESM.xlsx',
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                    'sheets': [name for name, _ in extracted]})
        if number == 4:
            name, cells = extracted[0]
            mapping = dict((cell, value) for cell, _, value in cells)
            if mapping['C1'] != 'ICISS x 5':
                raise ValueError('Unexpected source scale label; inspect workbook before conversion.')
            rows = [(mapping[f'A{i}'], float(mapping[f'B{i}']), float(mapping[f'C{i}'])/5) for i in range(2, 6)]
            write_csv(output/'conversion_lengths_nm.csv', ['sample', 'ISHE_length_nm', 'ICISS_length_nm'], rows)
    # Transcription verified visually against Supplementary Table III, printed p. 26.
    write_csv(output/'supplement_table_III.csv',
              ['sample', 'ISHE_ps', 'ISHE_uncertainty_ps', 'ICISS_ns', 'ICISS_uncertainty_ns',
               'lambda_ISHE_nm', 'lambda_ICISS_nm', 'theta_ISHE', 'theta_ICISS'],
              [('S-A',350,50,3.5,.5,8.13,29.51,.00232,-.000064),
               ('S-B',140,10,1.6,.2,7.34,23.11,.00294,-.000232),
               ('R-C',90,10,1.2,.1,7.74,29.53,.00252,.0002),
               ('R-D',70,10,.4,.1,11.37,24.91,.0101,.000762)])
    metadata['supplement_table_source'] = BASE+'41563_2024_1838_MOESM1_ESM.pdf'
    metadata['supplement_table_page'] = 'printed p. 26, PDF page 27'
    metadata['supplement_figure_S25'] = {'printed_page': 24, 'PDF_page': 25,
                                        'samples': ["R-D'", "S-D'"],
                                        'ICISS_lifetime_ps_approximate': 100,
                                        'uncertainty': 'not specified in caption',
                                        'scope': 'Separate batch, not main-text Figure 3 or Table III samples.'}
    (output/'provenance.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Extracted original cells and explicitly unscaled conversion lengths; source ambiguities retained.')


if __name__ == '__main__':
    main()
