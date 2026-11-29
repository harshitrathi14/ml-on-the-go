// An opt-in copy of the last result, kept in this browser only. Nothing here is sent anywhere.
const DATABASE = "ml-on-the-go", STORE = "saved", VERSION = 1;

function open(factory) {
  return new Promise((resolve, reject) => {
    if (!factory) { reject(new Error("This browser cannot keep a copy on this device.")); return; }
    const request = factory.open(DATABASE, VERSION);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = request.onblocked = () => reject(new Error("This browser would not open its on-device storage."));
  });
}

async function transact(factory, mode, work) {
  const database = await open(factory);
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE, mode);
      let result;
      transaction.oncomplete = () => resolve(result);
      transaction.onabort = transaction.onerror = () => reject(new Error(transaction.error?.name === "QuotaExceededError" ?
        "There is not enough free space on this device to keep a copy." : "The copy could not be kept on this device."));
      work(transaction.objectStore(STORE), value => { result = value; });
    });
  } finally { database.close(); }
}

// The small summary is stored apart from the rows so the page can offer a saved result without loading it.
export function saveSession(summary, session, factory = globalThis.indexedDB) {
  return transact(factory, "readwrite", store => { store.put(summary, "summary"); store.put(session, "session"); });
}
export function savedSummary(factory = globalThis.indexedDB) {
  return transact(factory, "readonly", (store, done) => { const request = store.get("summary"); request.onsuccess = () => done(request.result ?? null); });
}
export function loadSession(factory = globalThis.indexedDB) {
  return transact(factory, "readonly", (store, done) => { const request = store.get("session"); request.onsuccess = () => done(request.result ?? null); });
}
export function clearSession(factory = globalThis.indexedDB) {
  return transact(factory, "readwrite", store => { store.clear(); });
}
