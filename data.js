/* =====================================================================
   data.js: THE MADE-UP EXAMPLE DATA (40 invented invoices)
   Not from any real business. The exact same 40 rows are in network.py,
   so the web page and the Python script learn from identical data.
   If you change a row here, change it there too.

   The hidden pattern used to invent them (the network is never told this):
   a history of late payments matters most, especially on big invoices,
   a long gap since the last order adds risk, plus a little randomness.
   Four invoices (#2, #5, #12, #35) go against the pattern, as real customers sometimes do.
   ===================================================================== */

// The biggest value each fact can take. Used to rescale every fact to 0..1,
// so no fact looks more important just because its numbers are bigger.
const MAX_SIZE = 20000, MAX_DAYS = 180, MAX_PAST = 5;

// Each row: [invoice size in €, days since customer's last order, past late payments, paid late? (1 = yes, 0 = no)]
const INVOICE_ROWS = [
  // --- 32 TRAINING invoices (#1-#32): the network learns from these ---
  [250, 11, 5, 1],
  [17000, 10, 1, 1],  // #2 exception: big, reliable regular, paid late
  [11050, 131, 1, 0],
  [15300, 93, 1, 0],
  [2500, 15, 0, 1],  // #5 exception: small, reliable regular, paid late
  [4950, 158, 1, 0],
  [3100, 52, 3, 0],
  [1500, 164, 3, 1],
  [13600, 174, 3, 1],
  [16550, 7, 1, 0],
  [8500, 4, 0, 0],
  [17500, 150, 4, 0],  // #12 exception: lapsed slow payer, paid on time
  [14050, 124, 1, 0],
  [2800, 24, 5, 1],
  [3800, 114, 2, 0],
  [13700, 166, 3, 1],
  [13100, 166, 0, 0],
  [13000, 160, 5, 1],
  [11900, 173, 5, 1],
  [16350, 1, 3, 0],
  [14500, 99, 4, 1],
  [11150, 148, 2, 1],
  [14750, 99, 1, 0],
  [200, 4, 5, 1],
  [12600, 3, 3, 0],
  [14350, 179, 1, 1],
  [13000, 145, 3, 1],
  [2800, 179, 3, 1],
  [3200, 71, 1, 0],
  [17250, 132, 3, 1],
  [12200, 133, 5, 1],
  [4600, 105, 4, 1],
  // --- 8 UNSEEN TEST invoices (#33-#40): never used for training ---
  [3800, 100, 2, 0],
  [3600, 45, 2, 0],
  [3400, 1, 1, 1],  // #35 exception: reliable regular, paid late
  [2150, 158, 5, 1],
  [3500, 73, 2, 0],
  [7350, 65, 4, 1],
  [16000, 95, 4, 1],
  [11250, 53, 3, 1],
];

// Turn each row into what the network needs: three inputs scaled 0..1, and the answer.
const invoices = INVOICE_ROWS.map(([amount, days, past, late], k) => ({
  id: k + 1, amount, days, past, late,
  inputs: [amount / MAX_SIZE, days / MAX_DAYS, past / MAX_PAST]
}));

// The network trains on the first 32. The last 8 are kept back to test it on invoices it has never seen.
const trainingInvoices = invoices.slice(0, 32);
const testInvoices     = invoices.slice(32);
