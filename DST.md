# Build PIT WALL – Decision Tree Lab

I want to add a dedicated **Decision Tree Lab** to my existing PIT WALL Formula 1 machine learning website.

The website already has a Random Forest demonstration (RF Lab). Now I want a separate Decision Tree demonstration to help visitors understand how a single Decision Tree classifier works.

Use the existing PIT WALL design system and the Random Forest Lab as a visual reference.

## 1. Important rules
- First inspect the existing project structure and ML pipeline.
- Do not modify or break the existing Random Forest implementation.
- Do not change unrelated website functionality, pages, or navigation.
- Add a separate top-level **Decision Tree** tab next to **RF Lab**.
- Preserve the existing dark PIT WALL theme.
- Use real Formula 1 data and actual model predictions.
- Do not use fabricated predictions, tree paths, or evaluation metrics.

## 2. Decision Tree Lab interface

### A. Race and prediction selector

Provide interactive selectors for:
- Grand Prix / Race
- Lap number
- Driver

Example:
- Race: 2025 Abu Dhabi GP
- Lap: 30
- Driver: VER – Max Verstappen

Changing any selection must update the displayed input data and prediction.

### B. Step 1 – Input Data

Display the five features used in the existing Random Forest model:

- Log position
- Position × remaining race proportion
- Gap to leader
- Pace relative to leader
- Pit stops relative to field median

Reuse the existing feature engineering logic wherever appropriate.

Display actual feature values and simple explanations.

### C. Step 2 – How the Decision Tree Works

Create an interactive visualization of the actual standalone Decision Tree.

Show:
- Root node
- Decision nodes
- Feature conditions
- Left and right branches
- Leaf nodes
- Final classification

Highlight the exact path followed by the selected driver's input.

For example, a node might ask:

`Feature ≤ threshold?`

The input follows either the YES or NO branch until it reaches a leaf.

Use actual conditions and thresholds from the trained model. The example above is only illustrative.

### D. Step 3 – Prediction Result

Display:
- Selected driver
- Predicted class: WIN / NOT WIN
- Predicted probability
- Actual class
- Correct / Incorrect

Explain that the Decision Tree makes its prediction by following one path from the root node to a leaf node.

### E. Step 4 – Model Performance

Display genuine evaluation metrics from the held-out test dataset:

- Accuracy
- Precision
- Recall
- F1-score
- Log Loss
- Brier Score

Explain each metric in simple language.

Clearly identify the evaluation dataset and ensure metrics are calculated from the actual Decision Tree predictions.

## 3. Model implementation

Inspect the existing Random Forest training pipeline and reuse its dataset, feature engineering, target definition, and train/test split.

Train a separate standalone `DecisionTreeClassifier`.

Requirements:
- Target: 1 = eventual race winner, 0 = not eventual race winner.
- Use the same five input features.
- Use the same training and testing split as the existing Random Forest for a fair comparison.
- Set a reproducible random state.
- Choose and document suitable hyperparameters, such as `max_depth` and `min_samples_leaf`.
- Save the trained model using joblib.
- Export the actual tree structure for browser visualization.
- Avoid retraining the model whenever a visitor opens the page.

Do not simply select Tree #156 from the Random Forest and present it as the standalone Decision Tree model. These are different demonstrations.

## 4. Prediction consistency

The selected race, lap, and driver must use the same input snapshot throughout the demonstration.

The highlighted tree path, leaf probability, final prediction, and actual result must all correspond to that exact selection.

Do not use an average across all race laps as a real-time prediction.

If a requested race/lap/driver is unavailable, explain the limitation instead of displaying fake results.

## 5. UI design

Build a professional interactive motorsport analytics interface.

Include:
- Dark PIT WALL theme.
- Interactive race, lap, and driver selectors.
- Large visual decision-tree diagram.
- Highlighted prediction path.
- Clearly visible YES/NO branch labels.
- Distinct decision nodes and leaf nodes.
- Prediction probability display.
- Actual versus predicted result.
- Model performance cards.
- Responsive desktop and mobile layouts.

Keep the visualization educational and easy to follow.

## 6. Relationship with Random Forest Lab

The two labs must remain separate.

**Decision Tree Lab:**
One standalone tree makes a prediction.

**Random Forest Lab:**
300 decision trees contribute predictions that are combined into a forest prediction.

Add a simple comparison or navigation link between the two labs, but do not merge their models or calculations.

## 7. Final verification

Before finishing:
1. Verify the standalone Decision Tree is genuinely trained.
2. Verify the displayed tree structure comes from the saved model.
3. Verify the highlighted path matches the selected driver's features.
4. Verify the leaf probability and predicted class match the model output.
5. Verify evaluation metrics use the held-out test dataset.
6. Test changing race, lap, and driver.
7. Confirm the existing RF Lab still works exactly as before.
8. Confirm the website remains responsive.

## 8. Final report

Explain:
- Which files were created or modified.
- How the standalone Decision Tree was trained.
- Which hyperparameters were selected and why.
- How the tree visualization is generated.
- How predictions and evaluation metrics are calculated.
- How the Decision Tree differs from the Random Forest implementation.

**Final objective:** Visitors should be able to see exactly how a single Decision Tree classifies a Formula 1 driver-lap record, follow its decision path, understand its final prediction, and evaluate its performance.    I need to plave it like how the RF is placed in the index.html