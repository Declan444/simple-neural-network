# A simple neural network: will this invoice be paid late?

A tiny neural network built from scratch, with no machine-learning libraries,
that learns to predict whether an invoice will be paid late. There's an
interactive web page you can watch it learn on, and a matching Python script.

All the invoice data is **made up** for illustration.

## Open the web page

Double-click **`index.html`**. It opens in your web browser. It needs no
internet connection, no installation and no server.

Then press **Train** and watch the diagram, the error chart and the
predictions change.

## Run the Python script

You need Python 3 and NumPy. If you don't have NumPy, install it with:

```
pip install numpy
```

Then, from this folder:

```
python network.py
```

It uses the same 40 invoices as the web page: it trains on 32, keeps 8 back
as unseen test invoices, prints the error every 500 rounds, prints both scores
(for example `training: 29/32, unseen: 7/8`), then prints its predictions for
three example invoices.
Because it starts from random weights, the numbers differ slightly each run.

## What's in each file

| File          | What it does |
|---------------|--------------|
| `index.html`  | The page's structure: headings, panels, buttons. |
| `styles.css`  | All the styling. |
| `network.js`  | **Only the neural network**: creating weights, the forward pass, the error, backpropagation and weight updates. Heavily commented. |
| `data.js`     | The 40 made-up invoices: 32 for training, 8 kept back as unseen tests. Four of them deliberately break the pattern. |
| `app.js`      | Everything else: the diagram, chart, sliders, buttons and explainer. It calls `network.js`. |
| `network.py`  | The same network in Python (NumPy only), with matching names so you can compare it with `network.js` side by side. |

The network: 3 inputs → 4 hidden neurons → 1 output, sigmoid activation,
mean squared error, plain gradient descent with backpropagation.
21 adjustable numbers in total.

**Same data in both:** the 40 invoices are written out in full in both
`data.js` and `network.py`. If you change one, change the other to match.
