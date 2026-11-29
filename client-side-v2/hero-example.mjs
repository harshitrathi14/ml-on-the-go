import {exampleData} from "./examples.mjs";

const rupees = new Intl.NumberFormat("en-IN", {style: "currency", currency: "INR"});
const monthNames = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

function monthlySales(year) {
  const months = monthNames.map(name => ({name, paise: 0, count: 0}));
  for (const row of exampleData("shop-sales").rows) {
    if (!row.sale_date.startsWith(year + "-") || row.currency !== "INR") continue;
    const month = months[Number(row.sale_date.slice(5, 7)) - 1];
    month.paise += Math.round(Number(row.sales_amount) * 100);
    month.count++;
  }
  return months.map(month => ({
    name: month.name,
    average: month.count ? month.paise / (100 * month.count) : null,
  }));
}

export function mountHeroExample(container) {
  const document = container.ownerDocument;
  function element(tag, className, text) {
    const item = document.createElement(tag);
    item.className = "hero-example-" + className;
    if (text !== undefined) item.textContent = text;
    return item;
  }
  const year = 2025;
  const months = monthlySales(year);
  const peak = months.reduce((best, month) => month.average > best.average ? month : best);
  const top = Math.max(50, Math.ceil(peak.average / 50) * 50);
  const figure = element("figure", "figure");
  const caption = element("figcaption", "heading");
  const name = element("span", "name", "Shop sales");
  const mark = element("span", "mark");
  mark.setAttribute("aria-hidden", "true");
  name.prepend(mark);
  caption.append(name, element("span", "source", "Example data · " + year));
  const stat = element("div", "stat");
  stat.append(element("strong", "value", rupees.format(peak.average)),
    element("span", "description", "Average sale in " + peak.name + ", the highest month."));

  const plot = element("div", "plot");
  plot.setAttribute("role", "img");
  plot.setAttribute("aria-label", "Average sale by month in Indian rupees, " + year + ". " +
    months.map(month => month.name + " " + rupees.format(month.average)).join(", ") + ".");
  const axis = element("div", "axis");
  for (const amount of [top, top / 2, 0]) axis.append(element("span", "tick", "₹" + amount.toLocaleString("en-IN")));
  const bars = element("div", "bars");
  const labels = element("div", "labels");
  for (const [index, month] of months.entries()) {
    const bar = element("div", "bar");
    bar.style.setProperty("--bar-height", (100 * month.average / top) + "%");
    bar.title = month.name + " · " + rupees.format(month.average);
    if (month === peak) bar.classList.add("hero-example-peak");
    bars.append(bar);
    labels.append(element("span", "month", [0, 3, 6, 9, 11].includes(index) ? month.name.slice(0, 3) : ""));
  }
  plot.append(axis, bars, labels);
  figure.append(caption, stat, plot);
  container.replaceChildren(figure);
}
