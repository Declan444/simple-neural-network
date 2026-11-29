# =====================================================================
# network.py: THE SAME NEURAL NETWORK AS network.js, IN PYTHON
#
# 3 inputs -> 4 hidden neurons -> 1 output. Sigmoid "squash", mean squared
# error, plain gradient descent with backpropagation.
# The only library is NumPy, which does arithmetic on whole lists of numbers
# at once. No machine-learning libraries.
#
# The names (net, predict, trainOneRound, outputBlame...) match network.js
# so you can put the two files side by side and compare them line by line.
#
# Run it with:   python network.py
# =====================================================================

import numpy as np


# ---------------------------------------------------------------------
# THE MADE-UP EXAMPLE DATA: the same 40 invented invoices as data.js
# Four invoices (#2, #5, #12, #35) go against the pattern, as real customers sometimes do.
# ---------------------------------------------------------------------

# The biggest value each fact can take. Used to rescale every fact to 0..1.
MAX_SIZE, MAX_DAYS, MAX_PAST = 20000, 180, 5

# Each row: [invoice size in €, days since customer's last order, past late payments, paid late? (1 = yes, 0 = no)]
INVOICE_ROWS = [
    # --- 32 TRAINING invoices (#1-#32): the network learns from these ---
    [250, 11, 5, 1],
    [17000, 10, 1, 1],  # #2 exception: big, reliable regular, paid late
    [11050, 131, 1, 0],
    [15300, 93, 1, 0],
    [2500, 15, 0, 1],  # #5 exception: small, reliable regular, paid late
    [4950, 158, 1, 0],
    [3100, 52, 3, 0],
    [1500, 164, 3, 1],
    [13600, 174, 3, 1],
    [16550, 7, 1, 0],
    [8500, 4, 0, 0],
    [17500, 150, 4, 0],  # #12 exception: lapsed slow payer, paid on time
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
    # --- 8 UNSEEN TEST invoices (#33-#40): never used for training ---
    [3800, 100, 2, 0],
    [3600, 45, 2, 0],
    [3400, 1, 1, 1],  # #35 exception: reliable regular, paid late
    [2150, 158, 5, 1],
    [3500, 73, 2, 0],
    [7350, 65, 4, 1],
    [16000, 95, 4, 1],
    [11250, 53, 3, 1],
]


def scale(amount, days, past):
    """Turn real-world facts into the three 0..1 inputs the network uses."""
    return np.array([amount / MAX_SIZE, days / MAX_DAYS, past / MAX_PAST])


invoices = [{"inputs": scale(amount, days, past), "late": late}
            for amount, days, past, late in INVOICE_ROWS]

# The network trains on the first 32. The last 8 are kept back to test it on invoices it has never seen.
trainingInvoices = invoices[:32]
testInvoices     = invoices[32:]


# ---------------------------------------------------------------------
# THE NEURAL NETWORK
# ---------------------------------------------------------------------

# The 21 adjustable numbers ("weights" and "biases") the network learns.
net = {
    "hiddenWeights": None,  # 4 hidden neurons x 3 inputs = 12 weights (a 4-by-3 grid)
    "hiddenBiases":  None,  # 4 numbers: each hidden neuron's built-in lean, added before squashing
    "outputWeights": None,  # 4 weights: hidden neurons -> output
    "outputBias":    0.0,   # 1 number: the output neuron's built-in lean
}

# WEIGHT DECAY: how strongly weights are pulled back towards zero each round (see step 4 below).
WEIGHT_DECAY = 0.0005


# The "squash" (called sigmoid): turns any number into one between 0 and 1.
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Start from random numbers between -1 and +1. The network knows nothing yet.
def randomizeWeights():
    r = np.random.default_rng()
    net["hiddenWeights"] = r.uniform(-1, 1, size=(4, 3))
    net["hiddenBiases"]  = r.uniform(-1, 1, size=4)
    net["outputWeights"] = r.uniform(-1, 1, size=4)
    net["outputBias"]    = r.uniform(-1, 1)


# FORWARD PASS: make a guess for one invoice. inputs = [size, days, pastLate], each 0 to 1.
def predict(inputs):
    # Each hidden neuron: multiply each input by its weight, add them up, add the bias, squash.
    # ("@" means "multiply and add up": all 4 neurons' weighted sums in one go.)
    hidden = sigmoid(net["hiddenWeights"] @ inputs + net["hiddenBiases"])
    # The output neuron does exactly the same with the 4 hidden neurons' answers.
    output = sigmoid(net["outputWeights"] @ hidden + net["outputBias"])
    return hidden, output  # output = chance of late payment (0 to 1)


# MEASURE THE ERROR over many invoices: the average of the squared misses ("mean squared error").
def averageError(invoices):
    total = 0.0
    for invoice in invoices:
        _, output = predict(invoice["inputs"])
        total += (output - invoice["late"]) ** 2
    return total / len(invoices)


# ONE TRAINING ROUND: check every invoice, work out who's to blame, nudge every number.
def trainOneRound(invoices, learningRate):
    # Running totals of blame for each of the 21 numbers, added up over all invoices.
    blameHW, blameHB, blameOW = np.zeros((4, 3)), np.zeros(4), np.zeros(4)
    blameOB, totalError = 0.0, 0.0

    for invoice in invoices:
        hidden, output = predict(invoice["inputs"])

        # 1. MEASURE THE ERROR. late is 1 (paid late) or 0 (on time). Squared, so misses can't cancel out.
        miss = output - invoice["late"]
        totalError += miss * miss

        # 2. BLAME THE OUTPUT NEURON: the size of the miss x how sensitive its squash was at that point.
        outputBlame = 2 * miss * output * (1 - output)
        blameOB += outputBlame
        blameOW += outputBlame * hidden  # a weight carrying a strong signal gets more blame

        # 3. PASS THE BLAME BACKWARDS (backpropagation): each hidden neuron gets a share,
        #    depending on the weight connecting it to the output
        #    and on how sensitive its own squash was.
        hiddenBlame = outputBlame * net["outputWeights"] * hidden * (1 - hidden)
        blameHB += hiddenBlame
        # Every hidden neuron's blame x every input ("outer" = all 12 combinations at once).
        blameHW += np.outer(hiddenBlame, invoice["inputs"])

    # 4. NUDGE every number a small step in the direction that shrinks the error.
    #    Weights (not biases) are then shrunk slightly: a small pull back towards zero
    #    each round, so the network doesn't get overconfident ("weight decay").
    step, shrink = learningRate / len(invoices), 1 - learningRate * WEIGHT_DECAY
    net["hiddenWeights"] = (net["hiddenWeights"] - step * blameHW) * shrink
    net["hiddenBiases"]  -= step * blameHB
    net["outputWeights"] = (net["outputWeights"] - step * blameOW) * shrink
    net["outputBias"]    -= step * blameOB

    return totalError / len(invoices)  # the average ("mean squared") error for this round


# ---------------------------------------------------------------------
# TRAIN IT AND TRY IT
# ---------------------------------------------------------------------

if __name__ == "__main__":
    LEARNING_RATE = 3.0   # the same starting value as the slider on the web page
    ROUNDS = 5000

    randomizeWeights()
    print(f"Training on {len(trainingInvoices)} made-up invoices, keeping {len(testInvoices)} unseen "
          f"for testing (learning rate {LEARNING_RATE})\n")
    print(f"  Before training: average error {averageError(trainingInvoices):.4f}")

    for roundNumber in range(1, ROUNDS + 1):
        error = trainOneRound(trainingInvoices, LEARNING_RATE)  # the test invoices are never used here
        if roundNumber % 500 == 0:
            print(f"  Round {roundNumber:>5}: average error {error:.4f}")

    # How many it calls right: a guess over 50% counts as "late".
    def score(invoiceList):
        return sum((predict(v["inputs"])[1] > 0.5) == (v["late"] == 1) for v in invoiceList)

    # The unseen score is the one that matters: it shows whether the network learned the
    # pattern, rather than just memorising the invoices it trained on.
    print(f"\nInvoices called right -> training: {score(trainingInvoices)}/{len(trainingInvoices)}, "
          f"unseen: {score(testInvoices)}/{len(testInvoices)}\n")

    # Three new invoices the network has never seen (the same as presets on the web page).
    examples = [
        ("Small order, reliable regular",    2000,  10, 0),
        ("Big invoice, lapsed slow payer",  18000, 150, 4),
        ("Big invoice, reliable regular",   18000,  15, 0),
    ]
    print("Predictions for new invoices:")
    for name, amount, days, past in examples:
        _, output = predict(scale(amount, days, past))
        print(f"  {name:<32} €{amount:>6,}, {days:>3} days, {past} past late -> "
              f"{output * 100:.1f}% chance of late payment")
