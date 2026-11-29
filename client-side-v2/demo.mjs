// A deterministic fictitious dataset, generated entirely in the browser.
export function churnSample(batch = false) {
  let state = batch ? 19 : 23;
  const random = () => ((state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 4294967296);
  const rows = [];
  for (let day = 0; day < (batch ? 85 : 420); day++) {
    const tenure = 1 + Math.floor(random() * 48);
    const visits = Math.floor(random() * (batch ? 17 : 24));
    const tickets = Math.floor(random() * 5);
    const plan = random() < .58 ? "Monthly" : "Annual";
    const odds = -0.8 + .48 * tickets - .12 * visits - .02 * tenure + (plan === "Monthly" ? 1.35 : 0);
    const churn = random() < 1 / (1 + Math.exp(-odds));
    const date = new Date(Date.UTC(2023, 0, 1 + day + (batch ? 420 : 0))).toISOString().slice(0, 10);
    const row = { observed_on: date, tenure_months: String(tenure), visits_30d: String(visits),
      tickets_30d: String(tickets), plan, churned: churn ? "yes" : "no" };
    if (day % 37 === 0) row.visits_30d = "";
    rows.push(row);
  }
  return { columns: Object.keys(rows[0]), rows, name: batch ? "Sample · follow-up churn cohort" : "Sample · customer churn" };
}
