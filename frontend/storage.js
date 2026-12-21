// Keep reports (including evidence) out of synchronous localStorage.
export const read = (key, fallback) => {
  try {
    return JSON.parse(localStorage.getItem("tv." + key)) ?? fallback;
  } catch {
    return fallback;
  }
};
export function write(key, value) {
  try {
    localStorage.setItem("tv." + key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
export function reports(action, value) {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("terravise", 1);
    req.onupgradeneeded = () =>
      req.result.createObjectStore("reports", { keyPath: "id" });
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const db = req.result;
      const tx = db.transaction(
        "reports",
        action === "getAll" ? "readonly" : "readwrite",
      );
      const request = tx.objectStore("reports")[action](value);
      tx.oncomplete = () => {
        db.close();
        resolve(request.result);
      };
      tx.onabort = () => {
        db.close();
        reject(tx.error);
      };
    };
  });
}
