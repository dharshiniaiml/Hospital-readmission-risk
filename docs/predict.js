// Runs the trained trees in the browser. Same arithmetic as scikit-learn.
window.predictRisk = function (model, patient) {
  const x = model.order.map(f => f in model.options ? model.options[f].indexOf(patient[f]) : +patient[f]);
  let sum = model.base;
  for (const tree of model.trees) {
    let n = tree[0];
    while (n.length > 1) {
      const left = Array.isArray(n[1]) ? n[1].includes(x[n[0]]) : x[n[0]] <= n[1];
      n = tree[left ? n[2] : n[3]];
    }
    sum += n[0];
  }
  return 1 / (1 + Math.exp(-sum));
};
