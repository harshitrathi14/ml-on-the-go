import {checkWorkbookSize, datasetFromSheet} from "./workbook.mjs";
import "./vendor/workbook/read-excel-file.min.js";

let sheets, filename;
self.onmessage = async ({data}) => {
  try {
    if (data.file) {
      filename = data.file.name;
      const buffer = await data.file.arrayBuffer();
      checkWorkbookSize(buffer);
      sheets = await globalThis.readXlsxFile(buffer, {trim:false,parseNumber:text=>text});
      if (!sheets?.length) throw new Error("This workbook contains no worksheets.");
      self.postMessage({names:sheets.map(sheet=>sheet.sheet)});
    } else {
      const sheet = sheets?.[data.index];
      if (!sheet) throw new Error("Choose a sheet listed in this workbook.");
      self.postMessage({dataset:{...datasetFromSheet(sheet),name:filename + " · " + sheet.sheet}});
    }
  } catch (error) {
    self.postMessage({error:"Could not read this worksheet. " + error.message});
  }
};
