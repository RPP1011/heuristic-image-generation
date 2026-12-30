# Cross-scale neighbor forecasts

Before any evaluation, freeze these comparisons. Each makes one prediction from exactly the earlier 4,100 sites across views 60, 84, 120 and 168. No new image features or coordinates enter the readout. Fit source-to-target relations using only the 320 discovery frames. Use the 58 calibration masks only for linear ridge fitting, with the same loss and penalty rule as the earlier readout.

- **primary**. For each candidate in each view, align the candidate and two rings at offsets 2 and 4 target lattice steps with the other three views. Use the nearest source ID at each aligned point. Learn conditional expectations of the centered L0 and L1 target vectors by source ID and signed displacement. Keep separate tables for a coarser source and a finer source. Average valid forecasts across sources and directions within each ring. Append these three 56-D blocks to the existing 224-D ordered representation. Fit ridge.
- **tied**. Use the same source links, target IDs, geometry, 392-dimensional representation and loss, but tie transfer statistics across coarser/finer source scales. Scale direction is unavailable to the tables. Match aggregate pseudocount mass.
- **reversed**. Keep the primary readout frozen, but substitute the opposite source-scale table at inference.
- **baseline**. Replay the frozen earlier four-view ordered ridge regression.

The primary comparison is primary versus tied. Baseline assesses whether adding cross-view features is useful at all. Reversal checks reliance on scale direction. Separately measure center prediction error on the 80 unlabeled validation images. Score no test masks here. All final scoring is external.
