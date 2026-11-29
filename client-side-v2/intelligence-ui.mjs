const el = (doc, tag, text, className) => {
  const node = doc.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
};

function confidenceLabel(value) {
  const normalized = String(value || "").toLowerCase();
  if (/strong|high/.test(normalized)) return "Strong signal in this sheet";
  if (/moderate|medium|promising/.test(normalized)) return "Promising pattern to verify";
  if (/weak|low|limited/.test(normalized)) return "Early signal with limited evidence";
  return value || "Pattern found in this sheet";
}

function renderCard(doc, card, { primary = false } = {}) {
  const article = el(doc, "article", "", primary ? "intelligence-card primary-intelligence" : "intelligence-card");
  const heading = el(doc, primary ? "h3" : "h4", card.headline || card.title || "Pattern worth checking");
  article.append(heading);
  if (card.confidence) article.append(el(doc, "p", confidenceLabel(card.confidence), "signal-strength"));
  if (card.table?.rows?.length) {
    if (card.summary) article.append(el(doc, "p", card.summary, "finding-evidence"));
    const table = doc.createElement("table"), head = table.createTHead().insertRow();
    for (const name of card.table.headers) { const th = el(doc, "th", name); th.scope = "col"; head.append(th); }
    const body = table.createTBody();
    for (const cells of card.table.rows) {
      const row = body.insertRow();
      cells.forEach((value, i) => {
        if (i) { row.insertCell().textContent = value; return; }
        const th = el(doc, "th", value); th.scope = "row"; row.append(th);
      });
    }
    const box = el(doc, "div", "", "scroll-box finding-table"); box.append(table); article.append(box);
  } else if (card.evidence) article.append(el(doc, "p", card.evidence, "finding-evidence"));
  if (card.whyItMatters) article.append(el(doc, "h4", "Why this may matter"), el(doc, "p", card.whyItMatters));
  if (card.action) article.append(el(doc, "h4", "What you could try"), el(doc, "p", card.action));
  if (card.howToCheck) article.append(el(doc, "h4", "How to tell if it helped"), el(doc, "p", card.howToCheck));
  const limitations = Array.isArray(card.limitations) ? card.limitations.filter(Boolean) : [];
  if (limitations.length) {
    const details = el(doc, "details", "", "finding-limitations");
    details.append(el(doc, "summary", "What to keep in mind"));
    const list = el(doc, "ul");
    for (const item of limitations) list.append(el(doc, "li", item));
    details.append(list); article.append(details);
  }
  return article;
}

export function renderIntelligence(container, result, options = {}) {
  container.replaceChildren();
  const cards = (result?.cards || []).filter(card => card && (card.headline || card.title));
  container.hidden = !cards.length;
  if (!cards.length) return;
  const doc = container.ownerDocument;
  const heading = el(doc, "h3", options.title || "What else is worth knowing?");
  const intro = el(doc, "p", options.intro || "These are patterns in the records you opened. They are starting points to check, not proof that one thing caused another.", "result-intro");
  container.append(heading, intro, renderCard(doc, cards[0], {primary:true}));
  if (cards.length > 1) {
    const details = el(doc, "details", "", "guide-details more-intelligence");
    details.append(el(doc, "summary", "See " + (cards.length - 1) + " more " + (cards.length === 2 ? "finding" : "findings")));
    for (const card of cards.slice(1, 6)) details.append(renderCard(doc, card));
    container.append(details);
  }
  const monitoring = (result.monitoring || []).filter(Boolean);
  if (monitoring.length) {
    const details = el(doc, "details", "", "guide-details intelligence-checked");
    details.append(el(doc, "summary", "What to keep watching"));
    const list = el(doc, "ul");
    for (const item of monitoring) {
      const line = el(doc, "li");
      line.append(el(doc, "strong", item.title || "Future check"));
      if (item.howToCheck) line.append(doc.createTextNode(" — " + item.howToCheck));
      list.append(line);
    }
    details.append(list); container.append(details);
  }
  const checked = [...new Set(result.checked || [])];
  if (checked.length) {
    const details = el(doc, "details", "", "guide-details intelligence-checked");
    details.append(el(doc, "summary", "What the portal checked"));
    const list = el(doc, "ul");
    for (const item of checked.slice(0, 20)) list.append(el(doc, "li", item));
    details.append(list); container.append(details);
  }
}

export function intelligenceText(result, limit = 3) {
  return (result?.cards || []).slice(0, limit).flatMap(card => [card.headline || card.title, card.evidence, card.action, card.howToCheck]).filter(Boolean).join(" ");
}
