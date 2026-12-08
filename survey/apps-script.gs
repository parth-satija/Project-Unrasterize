/**
 * Google Apps Script backend for the Latency Perception Survey.
 *
 * Setup:
 * 1. Create a Google Sheet. Open Extensions > Apps Script and paste this file.
 * 2. Deploy > New deployment > type "Web app".
 *      Execute as: Me      Who has access: Anyone
 * 3. Copy the Web App URL (ends in /exec) into CONFIG.SCRIPT_URL in index.html.
 * 4. After editing this script later, create a NEW deployment version.
 */
const SHEET_NAME = 'Responses';
const HEADERS = [
  'rowId', 'timestamp', 'sessionId', 'experience', 'trial', 'latencyMs', 'distance',
  'response', 'trialSeconds', 'moveDegrees', 'avgFps', 'slowFrames', 'refreshes', 'avgPassMs', 'warps', 'warpCostMs', 'warpsPerFrame',
  'benchMethod', 'refreshHz', 'frameDivisor', 'benchPassMs', 'benchWarpFrameMs', 'benchWarpNoiseMs', 'benchWarpSpriteUs', 'benchWarpEventUs',
  'inputType', 'screen', 'dpr', 'userAgent'
];

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const data = JSON.parse(e.postData.contents);
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const sh = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
    if (sh.getLastRow() === 0) {
      sh.appendRow(HEADERS);
      sh.setFrozenRows(1);
    }

    // Skip rows already stored (makes client retries safe)
    const last = sh.getLastRow();
    const existing = new Set(last > 1 ? sh.getRange(2, 1, last - 1, 1).getValues().flat() : []);
    const rows = (data.rows || [])
      .filter(r => !existing.has(r.rowId))
      .map(r => HEADERS.map(h => (r[h] === undefined ? '' : r[h])));

    if (rows.length) {
      sh.getRange(sh.getLastRow() + 1, 1, rows.length, HEADERS.length).setValues(rows);
    }
    return ContentService.createTextOutput(JSON.stringify({ ok: true, added: rows.length }))
      .setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
      .setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}

function doGet() {
  return ContentService.createTextOutput('Latency survey endpoint is running.');
}
