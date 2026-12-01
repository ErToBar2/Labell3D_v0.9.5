"""Seeded global tile IDs, restart-safe triplet renaming, and XLSX provenance."""
from collections import defaultdict
from pathlib import Path
import csv,json,os,random,shutil,subprocess
from .clean_export import file_identity
from project import read_json,atomic_json,sha

# Sampling and execution defaults.
NUMERIC_NAMES_PARAM_MAKE_MAPPING_INTEGER_LIMIT = 6


# Module parameters. Explicit configuration overrides take precedence.
NUMERIC_NAMES_DEFAULT_SEED = 20261024



def camera_paths(output,bridges):
    return [p for bridge in bridges for p in sorted((Path(output)/'_audit'/bridge/'phases/ABC/cameras').glob('*.json'))]


def make_mapping(names,seed):
    names=sorted(set(names));numbers=list(range(1,len(names)+1));random.Random(seed).shuffle(numbers)
    if len(numbers)>1 and numbers==sorted(numbers):numbers=numbers[1:]+numbers[:1]
    width=max(NUMERIC_NAMES_PARAM_MAKE_MAPPING_INTEGER_LIMIT,len(str(len(names))))
    return {name:str(number).zfill(width) for name,number in zip(names,numbers)}


def rename_release(output,bridges,seed=NUMERIC_NAMES_DEFAULT_SEED):
    output=Path(output);folder=output/'_audit/naming';paths=camera_paths(output,bridges)
    names=set()
    for path in paths:
        for rows in read_json(path)['tiles'].values():names.update(r['tile_id'] for r in rows)
    plan_path=folder/'plan.json'
    if plan_path.exists():
        saved=read_json(plan_path)
        if saved['seed']!=seed or set(saved['mapping'])!=names:raise RuntimeError('Tile naming inventory changed')
        mapping=saved['mapping']
    else:
        mapping=make_mapping(names,seed);atomic_json(plan_path,dict(seed=seed,mapping=mapping))
    for path in paths:
        record=read_json(path);changed=False
        for rows in record['tiles'].values():
            for row in rows:
                stem=mapping[row['tile_id']]
                for kind,relative in list(row['files'].items()):
                    source=output/relative;target=source.with_name(stem+source.suffix)
                    if not source.resolve().is_relative_to(output.resolve()) or not target.resolve().is_relative_to(output.resolve()):
                        raise RuntimeError('Unsafe numeric rename path')
                    if source!=target:
                        if target.exists():
                            if sha(target)!=row['sha256'][kind]:raise RuntimeError('Numeric name collision')
                            if source.exists():
                                if sha(source)!=row['sha256'][kind]:raise RuntimeError('Source artifact changed during rename')
                                source.unlink()
                        elif source.exists():
                            if sha(source)!=row['sha256'][kind]:raise RuntimeError('Source artifact changed during rename')
                            source.replace(target)
                        else:raise RuntimeError('Missing source and numeric artifact')
                    row['files'][kind]=target.relative_to(output).as_posix()
                    row.setdefault('file_identity',{})[kind]=file_identity(target)
                row['numeric_id']=stem;changed=True
        if changed:atomic_json(path,record)
    membership=defaultdict(set);examples={}
    for path in paths:
        record=read_json(path)
        for variant,rows in record['tiles'].items():
            for row in rows:
                name=row['tile_id'];membership[name].add(variant)
                examples[name]=dict(bridge=path.parents[3].name,camera=record['camera_id'],split=record['role'],
                    x=row['x'],y=row['y'],source_image=record['source_image'])
    rows=[dict(numeric_id=mapping[name],original_tile_name=name,**examples[name],datasets=','.join(sorted(membership[name])))
          for name in sorted(mapping,key=lambda n:int(mapping[n]))]
    atomic_json(output/'tile_name_mapping.json',dict(seed=seed,rows=rows))
    csv_path=output/'tile_name_mapping.csv'
    with csv_path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['numeric_id','original_tile_name'])
        writer.writeheader();writer.writerows(rows)
    atomic_json(folder/'renamed.json',dict(status='complete',unique_tiles=len(rows),seed=seed,mapping_sha256=sha(output/'tile_name_mapping.json')))
    return rows


def workbook(output):
    """Portable XLSX writing using the public openpyxl dependency."""
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill
    from openpyxl.worksheet.table import Table,TableStyleInfo
    output=Path(output);data=read_json(output/'tile_name_mapping.json')
    book=Workbook();sheet=book.active;sheet.title='Tile mapping'
    sheet.append(['Numeric ID','Original tile name','Bridge','Camera','Split','Tile x','Tile y','Datasets','Source photo'])
    for row in data['rows']:
        sheet.append([int(row['numeric_id']),row['original_tile_name'],row['bridge'],row['camera'],row['split'],row['x'],row['y'],row['datasets'],row['source_image']])
    sheet.freeze_panes='C2';sheet.sheet_view.showGridLines=False
    for cell in sheet[1]:cell.font=Font(name='Arial',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='25445D')
    for column,width in dict(A=14,B=105,C=12,D=35,E=12,F=12,G=12,H=14,I=110).items():sheet.column_dimensions[column].width=width
    for cell in sheet['A'][1:]:cell.number_format='000000'
    if data['rows']:
        table=Table(displayName='TileNames',ref=f'A1:I{sheet.max_row}')
        table.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True);sheet.add_table(table)
    book.save(output/'tile_name_mapping.xlsx')
