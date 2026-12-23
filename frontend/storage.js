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
// Only load lightweight summaries at startup. Evidence and input previews stay
// in the detail store until a report is opened. Update the two atomically.
function summary({ id, chatId, saved, question, inputs, data }) {
  const { task_detected, latency_ms, timestamp_utc, input_images } = data.trace;
  return {
    id,
    chatId: chatId ?? id,
    saved,
    question,
    inputs: inputs.map(({ name }) => ({ name })),
    data: {
      answer: data.answer,
      trace: { task_detected, latency_ms, timestamp_utc, input_images },
    },
  };
}
export function reports(action, value) {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("terravise", 2);
    req.onupgradeneeded = (e) => {
      const summaries = req.result.createObjectStore("summaries", {
        keyPath: "id",
      });
      if (!e.oldVersion) {
        req.result.createObjectStore("reports", { keyPath: "id" });
        return;
      }
      const scan = req.transaction.objectStore("reports").openCursor();
      scan.onsuccess = () => {
        const cursor = scan.result;
        if (cursor) {
          summaries.put(summary(cursor.value));
          cursor.continue();
        }
      };
    };
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const db = req.result;
      const tx = db.transaction(
        ["reports", "summaries"],
        ["get", "getAll"].includes(action) ? "readonly" : "readwrite",
      );
      const summaries = tx.objectStore("summaries");
      const details = tx.objectStore("reports");
      const entry = action === "put" ? summary(value) : null;
      if (action === "deleteMany") {
        for (const id of value) {
          details.delete(id);
          summaries.delete(id);
        }
      }
      const request = action === "deleteMany" ? null :
        action === "getAll" ? summaries.getAll() : details[action](value);
      if (entry) summaries.put(entry);
      if (action === "delete" || action === "clear") summaries[action](value);
      tx.oncomplete = () => {
        db.close();
        resolve(entry || request?.result);
      };
      tx.onabort = () => {
        db.close();
        reject(tx.error);
      };
    };
  });
}
