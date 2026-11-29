const localHostnames = new Set(["localhost", "127.0.0.1", "[::1]"]);
const localEdition = { entitlement: "local" };

function validAccount(data) {
  return data?.authenticated === true && ["free", "locked", "paid", "paid-test"].includes(data.entitlement);
}

function description(account) {
  if (!account) return ["Checking access…", "Checking analysis access for your account."];
  switch (account.entitlement) {
    case "local": return ["Personal edition", "You can explore files, make predictions and save results on this computer for free."];
    case "free": return account.inProgress ?
      ["Your free check is running", "Your free check is in progress. It counts only when it finishes."] :
      ["1 free prediction check", "Your first completed prediction check is free. If it fails, you can try again."];
    case "paid-test": return ["Test paid access active", "Your test account has access to additional analyses."];
    case "paid": return ["Paid access active", "Your subscription includes access to additional analyses."];
    case "locked": return ["Free check used", "Your account has used its free analysis. Additional analyses require paid access."];
    default: return ["Plan unavailable", "We couldn’t check your plan. You can still open a spreadsheet and explore it."];
  }
}

export function mountAccess() {
  const el = id => document.getElementById(id);
  const dialog = el("access-dialog");
  let account = null, refreshRequest, sequence = 0, updatingAccount = false;
  let offer = null, offerRequest, checkoutLink = "";

  function render() {
    const [meter, detail] = description(account);
    el("access-meter").textContent = meter;
    el("access-detail").textContent = detail;
    el("prediction-allowance").textContent = account?.entitlement === "local" ? "This check runs free on your device." :
      account?.entitlement === "free" ? "Exploring is free. Completing this check uses your one free prediction check." :
      account?.entitlement === "locked" ? "Exploring is free. Your next prediction check requires paid access." :
      account?.entitlement?.startsWith("paid") ? "Your plan includes this prediction check." :
      "Exploring is free. Your account controls access to prediction checks.";
    const local = account?.entitlement === "local";
    const test = account?.testCheckoutEnabled === true && account.checkoutMode === "test";
    const live = account?.checkoutMode === "razorpay" && ["locked", "paid"].includes(account.entitlement);
    el("access-scope").hidden = local;
    el("access-checkout").hidden = !(test && account.entitlement === "locked");
    el("access-subscription").hidden = !live;
    el("access-payment-start").hidden = Boolean(checkoutLink) || account?.entitlement === "paid";
    el("access-payment-start").disabled = updatingAccount || !offer;
    el("access-payment-link").hidden = !checkoutLink || account?.entitlement === "paid";
    el("access-payment-refresh").disabled = updatingAccount;
    el("access-reset-settings").hidden = !test || !["locked", "paid-test"].includes(account.entitlement);
    el("access-retry").hidden = account?.entitlement !== "unavailable";
    el("access-buy").disabled = updatingAccount;
    el("access-reset").disabled = updatingAccount;
  }
  function show() {
    render();
    if (!dialog.open) dialog.showModal();
    if (!el("access-subscription").hidden) void loadOffer();
  }

  async function fetchAccess(path, body) {
    const response = await fetch("/api/access" + path, {
      method: body === undefined ? "GET" : "POST", credentials: "same-origin", cache: "no-store",
      headers: body === undefined ? { Accept: "application/json" } : { Accept: "application/json", "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(15000),
    });
    const asJson = response.headers.get("content-type")?.includes("application/json");
    const data = asJson ? await response.json() : null;
    return {response, asJson, data};
  }
  async function request(path = "", body) {
    const order = ++sequence;
    const {response, asJson, data} = await fetchAccess(path, body);
    if (!path && localHostnames.has(location.hostname) && (response.status === 404 || (response.ok && !asJson))) {
      if (order === sequence) { account = localEdition; render(); }
      return localEdition;
    }
    if (validAccount(data) && order === sequence) { account = data; render(); }
    if (!response.ok || !validAccount(data)) {
      const message = data?.error || (response.status === 401
        ? "Open the hosted workbench while signed in, then retry the access check."
        : "The service could not verify analysis access. Retry the access check.");
      throw Object.assign(new Error(message), { status: response.status, code: data?.code });
    }
    return data;
  }

  async function billing(path, body) {
    const {response, data} = await fetchAccess(path, body);
    if (!response.ok || !data) throw new Error(data?.error || "Could not reach the payment service. Try again.");
    return data;
  }
  async function loadOffer() {
    if (offerRequest) return offerRequest;
    el("access-offer").textContent = "Loading subscription terms…";
    offer = null; checkoutLink = ""; el("access-payment-link").removeAttribute("href"); render();
    offerRequest = billing("/offer").then(result => {
      const unit = { daily: "day", weekly: "week", monthly: "month", quarterly: "quarter", yearly: "year" }[result.period];
      if (typeof result.price !== "string" || !result.price || !Number.isInteger(result.amount) ||
          !unit || !Number.isInteger(result.interval) || result.interval < 1 ||
          !Number.isInteger(result.totalCount) || result.totalCount < 1) {
        throw new Error("Subscription terms are unavailable. Check again before starting checkout.");
      }
      const cadence = result.interval === 1 ? "per " + unit : "every " + result.interval + " " + unit + "s";
      el("access-offer").textContent = (result.name || "Subscription") + " · " + result.price + " " + cadence +
        " for up to " + result.totalCount + " billing cycle" + (result.totalCount === 1 ? "" : "s") + ".";
      offer = result;
    }).catch(error => { el("access-offer").textContent = error.message; })
      .finally(() => { offerRequest = null; render(); });
    return offerRequest;
  }

  async function updateSubscription(action) {
    if (updatingAccount || account?.checkoutMode !== "razorpay" || (action === "/checkout" && !offer)) return;
    updatingAccount = true; render();
    try {
      const result = await billing(action, {});
      if (result.active === true) {
        checkoutLink = "";
        await refresh();
        el("access-message").textContent = account?.entitlement === "paid" ?
          "Your paid access is active." : "Checkout received. Refresh the subscription to check activation.";
      } else if (action === "/checkout") {
        const url = new URL(result.checkoutUrl);
        if (url.protocol !== "https:" || url.hostname !== "rzp.io" || url.port || url.username || url.password) {
          throw new Error("The provider did not return a valid Razorpay checkout link.");
        }
        checkoutLink = url.href;
        el("access-payment-link").href = checkoutLink;
        el("access-message").textContent = "Your checkout link is ready. Razorpay opens in a new tab.";
      } else {
        await refresh();
        el("access-message").textContent = "Paid access is awaiting provider confirmation.";
      }
    } catch (error) { el("access-message").textContent = error.message; }
    finally { updatingAccount = false; render(); }
  }

  async function refresh() {
    if (refreshRequest) return refreshRequest;
    const update = request().catch(error => {
      account = { entitlement: "unavailable" };
      el("access-message").textContent = error.message;
      render();
      return account;
    });
    refreshRequest = update;
    try { return await update; }
    finally { if (refreshRequest === update) refreshRequest = undefined; }
  }

  // Reserve, complete and release are idempotent for each run ID. Reuse the
  // original ID after an ambiguous network result to avoid double spending.
  async function runAction(path, ticket) {
    if (ticket.local) return {};
    const body = { runId: ticket.runId };
    try { return await request(path, body); }
    catch (error) {
      if (error.status > 0 && error.status < 500) throw error;
      return request(path, body);
    }
  }
  async function begin(runId = crypto.randomUUID()) {
    if (!account || account.entitlement === "unavailable") await refresh();
    if (account?.entitlement === "local") return { runId, local: true };
    if (account?.entitlement === "unavailable") { show(); return null; }
    const ticket = { runId, local: false };
    try {
      const result = await runAction("/start", ticket);
      if (!result.authorized) throw new Error("The service did not authorize this analysis.");
      return ticket;
    } catch (error) {
      if (error.code === "payment_required" || error.status === 402) {
        el("access-message").textContent = "";
        show(); return null;
      }
      throw error;
    }
  }
  async function complete(ticket) {
    if (!ticket || ticket.local) return;
    const result = await runAction("/complete", ticket);
    if (!result.completed) throw new Error("The service could not confirm completion. Retry this analysis.");
  }
  async function release(ticket) {
    if (!ticket || ticket.local) return;
    await runAction("/release", ticket);
  }
  async function updateTestAccount(action) {
    if (updatingAccount || !account?.testCheckoutEnabled || account.checkoutMode !== "test") return;
    updatingAccount = true; render();
    try {
      await request(action, {});
      el("access-message").textContent = action === "/reset" ? "Your test account has been reset." :
        "Test access is active. Close this dialog and run your next analysis.";
    } catch (error) { el("access-message").textContent = error.message; }
    finally { updatingAccount = false; render(); }
  }
  el("access-open").addEventListener("click", () => {
    el("access-message").textContent = ""; show();
    void refresh().then(() => {
      if (dialog.open && !el("access-subscription").hidden && !offer && !offerRequest) void loadOffer();
    });
  });
  el("access-close").addEventListener("click", () => dialog.close());
  el("access-retry").addEventListener("click", () => { el("access-message").textContent = ""; void refresh(); });
  el("access-buy").addEventListener("click", () => void updateTestAccount("/test-checkout"));
  el("access-payment-start").addEventListener("click", () => void updateSubscription("/checkout"));
  el("access-payment-refresh").addEventListener("click", () => void updateSubscription("/refresh"));
  el("access-reset").addEventListener("click", () => {
    if (confirm("Restore the free analysis and clear simulated paid access for this test account?")) {
      void updateTestAccount("/reset");
    }
  });
  void refresh();
  return { refresh, begin, complete, release };
}
