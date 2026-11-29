// network.js: THE NEURAL NETWORK AND NOTHING ELSE. 3 inputs -> 4 hidden neurons -> 1 output.
// No libraries, no drawing, no buttons. The page (app.js) calls these functions.

// The 21 adjustable numbers ("weights" and "biases") the network learns.
const net = {
  hiddenWeights: [], // 4 hidden neurons x 3 inputs = 12 weights
  hiddenBiases:  [], // 4 numbers: each hidden neuron's built-in lean, added before squashing
  outputWeights: [], // 4 weights: hidden neurons -> output
  outputBias:    0   // 1 number: the output neuron's built-in lean
};

// WEIGHT DECAY: how strongly weights are pulled back towards zero each round (see step 4 below).
const WEIGHT_DECAY = 0.0005;

// The "squash" (called sigmoid): turns any number into one between 0 and 1.
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

// Start from random numbers between -1 and +1. The network knows nothing yet.
function randomizeWeights() {
  const r = () => Math.random() * 2 - 1;
  net.hiddenWeights = [0, 1, 2, 3].map(() => [r(), r(), r()]);
  net.hiddenBiases  = [r(), r(), r(), r()];
  net.outputWeights = [r(), r(), r(), r()];
  net.outputBias    = r();
}

// FORWARD PASS: make a guess for one invoice. inputs = [size, days, pastLate], each 0 to 1.
function predict(inputs) {
  // Each hidden neuron: multiply each input by its weight, add them up, add the bias, squash.
  const hidden = net.hiddenWeights.map((w, j) =>
    sigmoid(w[0] * inputs[0] + w[1] * inputs[1] + w[2] * inputs[2] + net.hiddenBiases[j]));
  // The output neuron does exactly the same with the 4 hidden neurons' answers.
  let sum = net.outputBias;
  hidden.forEach((h, j) => sum += h * net.outputWeights[j]);
  return { hidden, output: sigmoid(sum) }; // output = chance of late payment (0 to 1)
}

// MEASURE THE ERROR over many invoices: the average of the squared misses ("mean squared error").
function averageError(invoices) {
  let total = 0;
  for (const invoice of invoices) total += (predict(invoice.inputs).output - invoice.late) ** 2;
  return total / invoices.length;
}

// ONE TRAINING ROUND: check every invoice, work out who's to blame, nudge every number.
function trainOneRound(invoices, learningRate) {
  // Running totals of blame for each of the 21 numbers, added up over all invoices.
  const blameHW = [0, 1, 2, 3].map(() => [0, 0, 0]), blameHB = [0, 0, 0, 0], blameOW = [0, 0, 0, 0];
  let blameOB = 0, totalError = 0;

  for (const invoice of invoices) {
    const { hidden, output } = predict(invoice.inputs);

    // 1. MEASURE THE ERROR. late is 1 (paid late) or 0 (on time). Squared, so misses can't cancel out.
    const miss = output - invoice.late;
    totalError += miss * miss;

    // 2. BLAME THE OUTPUT NEURON: the size of the miss x how sensitive its squash was at that point.
    const outputBlame = 2 * miss * output * (1 - output);
    blameOB += outputBlame;

    hidden.forEach((h, j) => {
      blameOW[j] += outputBlame * h; // a weight carrying a strong signal gets more blame
      // 3. PASS THE BLAME BACKWARDS (backpropagation): each hidden neuron gets a share,
      //    depending on the weight connecting it to the output
      //    and on how sensitive its own squash was.
      const hiddenBlame = outputBlame * net.outputWeights[j] * h * (1 - h);
      blameHB[j] += hiddenBlame;
      invoice.inputs.forEach((x, i) => blameHW[j][i] += hiddenBlame * x);
    });
  }

  // 4. NUDGE every number a small step in the direction that shrinks the error.
  //    Weights (not biases) are then shrunk slightly: a small pull back towards zero
  //    each round, so the network doesn't get overconfident ("weight decay").
  const step = learningRate / invoices.length, shrink = 1 - learningRate * WEIGHT_DECAY;
  net.hiddenWeights.forEach((w, j) => {
    w.forEach((_, i) => w[i] = (w[i] - step * blameHW[j][i]) * shrink);
    net.hiddenBiases[j]  -= step * blameHB[j];
    net.outputWeights[j] = (net.outputWeights[j] - step * blameOW[j]) * shrink;
  });
  net.outputBias -= step * blameOB;

  return totalError / invoices.length; // the average ("mean squared") error for this round
}
