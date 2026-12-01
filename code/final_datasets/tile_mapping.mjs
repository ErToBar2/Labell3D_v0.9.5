import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const require=createRequire(path.join(process.env.EXPORT_NODE_ROOT,'artifact-entry.cjs'));
const {Workbook,SpreadsheetFile}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const root=path.resolve(process.argv[2]);
const data=JSON.parse(await fs.readFile(path.join(root,'tile_name_mapping.json'),'utf8'));
const book=Workbook.create(), sheet=book.worksheets.add('Tile mapping');
sheet.showGridLines=false;
const header=['Numeric ID','Original tile name','Bridge','Camera','Split','Tile x','Tile y','Datasets','Source photo'];
sheet.getRange('A1').values=[['Tile name mapping']];
sheet.getRange('A2').values=[[`Seed ${data.seed}; one numerical ID per original tile name across all datasets.`]];
sheet.getRange('A4:I4').values=[header];
for(let start=0;start<data.rows.length;start+=4000){
 const rows=data.rows.slice(start,start+4000).map(r=>[Number(r.numeric_id),r.original_tile_name,r.bridge,r.camera,r.split,r.x,r.y,r.datasets,r.source_image]);
 sheet.getRangeByIndexes(start+4,0,rows.length,9).values=rows;
}
const end=data.rows.length+4;
sheet.getRange(`A1:I${Math.max(4,end)}`).format.font={name:'Arial',size:10};
sheet.getRange('A1').format.font={name:'Arial',size:14,bold:true};
sheet.getRange('A4:I4').format={fill:'#25445D',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},rowHeight:23,horizontalAlignment:'center'};
const widths=[14,105,12,35,12,12,12,14,110];
for(let col=0;col<9;col++)sheet.getRangeByIndexes(3,col,Math.max(1,end-3),1).format.columnWidth=widths[col];
if(data.rows.length){
 sheet.getRange(`A5:A${end}`).setNumberFormat('000000');
 sheet.getRange(`F5:G${end}`).setNumberFormat('#,##0');
 const table=sheet.tables.add(`A4:I${end}`,true,'TileNames');table.style='TableStyleMedium2';
}
sheet.freezePanes.freezeRows(4);sheet.freezePanes.freezeColumns(2);
book.recalculate();
const inspection=await book.inspect({kind:'region',sheetId:sheet.name,range:'A4:H8',maxChars:1800,tableMaxRows:5,tableMaxCols:8});
await fs.mkdir(path.join(root,'_audit/naming'),{recursive:true});
await fs.writeFile(path.join(root,'_audit/naming/workbook-inspection.json'),inspection.ndjson);
const preview=await book.render({sheetName:sheet.name,range:'A1:H12',scale:1.25,format:'png'});
await fs.writeFile(path.join(root,'_audit/naming/workbook-preview.png'),new Uint8Array(await preview.arrayBuffer()));
const file=await SpreadsheetFile.exportXlsx(book);await file.save(path.join(root,'tile_name_mapping.xlsx'));
console.log(`XLSX mapping exported: ${data.rows.length} unique tiles`);
