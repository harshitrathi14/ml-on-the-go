import test from "node:test";
import assert from "node:assert/strict";
import { zipSync, strToU8 } from "fflate";
import readXlsxFile from "read-excel-file/universal";
import { checkWorkbookSize, datasetFromSheet, spreadsheetFormat } from "./workbook.mjs";

const sheetNs = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const relNs = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const textCell = (ref, text) => '<c r="' + ref + '" t="inlineStr"><is><t>' + text + '</t></is></c>';
function fixture() {
  const files = {
    "_rels/.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="' + relNs + '/officeDocument" Target="xl/workbook.xml"/></Relationships>',
    "xl/workbook.xml": '<workbook xmlns="' + sheetNs + '" xmlns:r="' + relNs + '"><sheets><sheet name="Notes" sheetId="1" r:id="rId1"/><sheet name="Training" sheetId="2" r:id="rId2"/></sheets></workbook>',
    "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + [1,2].map(i=>'<Relationship Id="rId'+i+'" Type="'+relNs+'/worksheet" Target="worksheets/sheet'+i+'.xml"/>').join("") + '</Relationships>',
    "xl/worksheets/sheet1.xml": '<worksheet xmlns="'+sheetNs+'"><sheetData><row r="1">'+textCell("A1","Instructions")+'</row></sheetData></worksheet>',
    "xl/worksheets/sheet2.xml": '<worksheet xmlns="'+sheetNs+'"><sheetData><row r="1">'+["ID","observed_on","event","amount"].map((v,i)=>textCell("ABCD"[i]+"1",v)).join("")+'</row><row r="2">'+textCell("A2","00123")+'<c r="B2" t="d"><v>2025-02-13T00:00:00.000Z</v></c><c r="C2" t="b"><v>1</v></c><c r="D2"><v>18.05</v></c></row><row r="3">'+textCell("A3","00456")+'<c r="C3" t="b"><v>0</v></c></row></sheetData></worksheet>',
  };
  return zipSync(Object.fromEntries(Object.entries(files).map(([k,v])=>[k,strToU8(v)])));
}
test("reads a real workbook, keeps sheet names, dates, text IDs, flags and partially missing rows", async()=>{
  const bytes=fixture(); checkWorkbookSize(bytes.buffer);
  const sheets=await readXlsxFile(bytes,{trim:false,parseNumber:text=>text});
  assert.deepEqual(sheets.map(s=>s.sheet),["Notes","Training"]);
  assert.deepEqual(datasetFromSheet(sheets[1]),{columns:["ID","observed_on","event","amount"],rows:[
    {ID:"00123",observed_on:"2025-02-13",event:"true",amount:"18.05"},
    {ID:"00456",observed_on:"",event:"false",amount:""}
  ]});
  assert.throws(()=>datasetFromSheet(sheets[0]),/at least one data row/);
});
test("invalid inputs explain how to recover, and headers are validated before conversion",()=>{
  assert.equal(spreadsheetFormat("LEADS.XLSX"),"xlsx");assert.equal(spreadsheetFormat("training.csv"),"csv");
  assert.throws(()=>spreadsheetFormat("legacy.xls"),/save it as .xlsx/);
  assert.throws(()=>checkWorkbookSize(new ArrayBuffer(5)),/readable/);
  for(const data of [[[null]], [["x",null],["hello","x"]], [["y","y"],[1,2]]])
    assert.throws(()=>datasetFromSheet({data}),/empty|name/);
  const sample=datasetFromSheet({data:[[null],["__proto__","value"],[null,null],["002",0]]});
  assert.equal(Object.getPrototypeOf(sample.rows[0]),Object.prototype);
  assert.equal(sample.rows[0].__proto__,"002");assert.equal(sample.rows[0].value,"0");
});
