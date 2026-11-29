// XLSX archives are expanded and parsed in a short-lived browser worker.
const suffix = name => name.slice(name.lastIndexOf(".") + 1).toLowerCase();
export function spreadsheetFormat(name) {
  const format = suffix(name);
  if (format === "xlsx") return "xlsx";
  if (format === "xls") throw new Error("Open this older .xls workbook in Excel and save it as .xlsx or CSV.");
  if (format !== "csv" && name.includes(".")) throw new Error("Choose an Excel .xlsx workbook or a CSV file.");
  return "csv";
}

// Inspect the ZIP directory before decompressing a workbook in device memory.
export function checkWorkbookSize(buffer) {
  const data = new DataView(buffer);
  const fail = () => { throw new Error("This is not a readable .xlsx workbook. Save a fresh .xlsx or CSV copy."); };
  if (data.byteLength > 32 * 1024 * 1024) throw new Error("Choose a workbook under 32 MiB.");
  let end = data.byteLength - 22;
  const min = Math.max(0, end - 65535);
  while (end >= min && !(data.getUint32(end,true) === 0x06054b50 && end + 22 + data.getUint16(end+20,true) === data.byteLength)) end--;
  if (end < min || data.getUint16(end+4,true) || data.getUint16(end+6,true)) fail();
  const entries = data.getUint16(end+10,true);
  let p = data.getUint32(end+16,true), total = 0;
  if (!entries || entries > 4096) throw new Error("This workbook has too many components. Export the worksheet you need as CSV.");
  for (let i = 0; i < entries; i++) {
    if (p + 46 > end || data.getUint32(p,true) !== 0x02014b50) fail();
    total += data.getUint32(p+24,true);
    if (total > 96 * 1024 * 1024) throw new Error("This workbook expands beyond 96 MiB. Export the worksheet you need as CSV.");
    p += 46 + data.getUint16(p+28,true) + data.getUint16(p+30,true) + data.getUint16(p+32,true);
  }
  if (p > end) fail();
}

function cellText(cell) {
  if (cell == null) return "";
  if (cell instanceof Date && Number.isFinite(cell.valueOf())) return cell.toISOString().replace(/T00:00:00\.000Z$/, "");
  if (typeof cell === "string" || typeof cell === "boolean" || (typeof cell === "number" && Number.isFinite(cell))) return String(cell);
  throw new Error("A cell contains an Excel error or an unsupported value. Correct the cell and save again.");
}

export function datasetFromSheet(sheet) {
  const matrix = sheet.data;
  const first = matrix.findIndex(cells => cells?.some(cell => cellText(cell).trim()));
  if (first < 0) throw new Error("This worksheet is empty. Choose a sheet with column headers and data.");
  const columns = matrix[first].map(value => cellText(value).trim());
  if (columns.some(name => !name)) throw new Error("Every worksheet column needs a name in the header row.");
  if (new Set(columns).size !== columns.length) throw new Error("Worksheet column names must be unique.");
  const rows = [];
  for (let i = first + 1; i < matrix.length; i++) {
    const values = matrix[i] || [];
    if (!values.some(cell => cellText(cell).trim())) continue;
    rows.push(Object.fromEntries(columns.map((name,index) => [name,cellText(values[index])])));
  }
  if (!rows.length) throw new Error("This worksheet needs at least one data row below the header.");
  return {columns,rows};
}

export function openWorkbook(file, chooseSheet, signal) {
  return new Promise((resolve,reject) => {
    if (signal.aborted) { reject(new DOMException("File selection cancelled.","AbortError")); return; }
    const worker = new Worker(new URL("./workbook.worker.mjs",import.meta.url),{type:"module"});
    function finish(settle,value) {
      worker.terminate(); signal.removeEventListener("abort",aborted); settle(value);
    }
    function aborted() { finish(reject,new DOMException("File selection cancelled.","AbortError")); }
    signal.addEventListener("abort",aborted,{once:true});
    worker.onerror = () => finish(reject,new Error("The browser could not open the workbook. You can also export the worksheet as CSV."));
    worker.onmessage = async ({data}) => {
      if (data.error) { finish(reject,new Error(data.error)); return; }
      if (data.dataset) { finish(resolve,data.dataset); return; }
      try {
        const index = data.names.length === 1 ? 0 : await chooseSheet(data.names,file.name,signal);
        if (!signal.aborted) worker.postMessage({index});
      } catch (error) { finish(reject,error); }
    };
    worker.postMessage({file});
  });
}

export function chooseWorkbookSheet(names,filename,signal) {
  return new Promise((resolve,reject) => {
    const dialog = document.createElement("dialog");
    dialog.className = "card workbook-dialog";
    const title = document.createElement("h2"), form = document.createElement("form"), label = document.createElement("label");
    title.textContent = "Choose a worksheet"; dialog.setAttribute("aria-label",title.textContent);
    form.method = "dialog"; label.className = "field"; label.textContent = "Worksheet in " + filename;
    const picker = document.createElement("select"); picker.required = true; picker.autofocus = true;
    picker.append(new Option("Choose a worksheet",""),...names.map((name,i)=>new Option(name,String(i))));
    label.append(picker); form.append(label);
    const row = document.createElement("div"); row.className = "action-row";
    const use = document.createElement("button"), cancel = document.createElement("button");
    use.type = "submit"; use.className = "button primary"; use.value = "use"; use.textContent = "Use selected worksheet";
    cancel.type = "button"; cancel.className = "button secondary"; cancel.textContent = "Cancel";
    const abort = () => dialog.close("cancel");
    cancel.onclick = abort; row.append(use,cancel); form.append(row); dialog.append(title,form); document.body.append(dialog);
    dialog.addEventListener("close",() => {
      signal.removeEventListener("abort",abort); dialog.remove();
      if (dialog.returnValue === "use" && picker.value && !signal.aborted) resolve(Number(picker.value));
      else reject(new DOMException("File selection cancelled.","AbortError"));
    },{once:true});
    if (signal.aborted) { dialog.remove(); reject(new DOMException("File selection cancelled.","AbortError")); return; }
    signal.addEventListener("abort",abort,{once:true}); dialog.showModal();
  });
}
