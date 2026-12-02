# Build PIT WALL – Random Forest Explorer (RF Lab)

I want to build a dedicated **Random Forest Lab** section in my existing PIT WALL Formula 1 machine learning website.

Use the previously shared Random Forest Explorer mockup as the visual reference. Recreate its layout and experience while adapting it to my existing website's design system.

## 1. Important rules
- First inspect the existing project structure, source code, data files, and current Random Forest implementation.
- Understand how the existing model is trained and how its predictions are generated before making changes.
- Do not rebuild or replace the existing Random Forest model unnecessarily.
- Do not modify unrelated pages, navigation, features, or business logic.
- Preserve the existing PIT WALL theme, typography, colors, components, and responsive design.
- This task is specifically for Random Forest. Do not add Conditional Logit.
- Do not create the separate Decision Tree tab yet.

## 2. Create the RF Lab interface

Add a dedicated **RF Lab** section to the existing website.

The interface should contain these sections:

### A. Race and prediction selector
Provide interactive selectors for:
- Grand Prix / Race
- Lap number
- Driver

Example selection:
- Race: 2025 Abu Dhabi GP
- Lap: 30
- Driver: VER – Max Verstappen

When the user changes a selection, all prediction details must update accordingly.

### B. Step 1 – Input Data
Display the actual feature values passed into the Random Forest model for the selected driver and lap.

Use the existing five model features:
- Log position
- Position × remaining race proportion
- Gap to leader
- Pace relative to leader
- Pit stops relative to field median

Show readable labels, actual values, and brief explanations of what each feature means.

Do not invent feature values.

### C. Step 2 – Explore an Individual Decision Tree
Allow the user to select an individual tree from the actual trained Random Forest.

For example:
- Tree #1
- Tree #87
- Tree #156
- Tree #300

Display the selected tree's real decision path for the selected driver's input.

Requirements:
- Show the actual decision nodes and conditions.
- Highlight the path followed by the selected driver.
- Display the leaf prediction/probability.
- Changing the tree selection must update the decision path and result.
- Make the visualization understandable for beginners.

Do not generate fake decision branches or hardcode sample predictions.

### D. Step 3 – All 300 Trees
Explain how Random Forest combines predictions from multiple decision trees.

Display:
- Total number of trees.
- Individual tree prediction probabilities.
- Average forest probability.
- WIN and NOT WIN probability distribution.

Use the actual outputs of all 300 trained trees.

The forest aggregation should correctly follow the existing model's prediction logic. Do not introduce an arbitrary 50% vote threshold or change the model's classification process.

### E. Step 4 – Final Prediction
Display a clear final result for the selected driver and lap:

- Driver name
- Predicted class: WIN / NOT WIN
- Predicted probability
- Actual class
- Correct / Incorrect prediction

Make the distinction between probability and classification clear.

### F. Step 5 – Model Performance
Display genuine evaluation metrics from the existing test dataset.

Include:
- Accuracy
- Precision
- Recall
- F1-score
- Log Loss
- Brier Score

Clearly explain each metric in beginner-friendly language.

Do not invent metrics or calculate them from illustrative data.

Make clear that these are evaluation metrics from the held-out test dataset, not the performance of one selected driver.

## 3. Data and model correctness – extremely important

The project already contains a trained Random Forest model and related data files.

Inspect the existing files, especially:
- build_data.py
- data/rf_predictions.json
- data/rf_model.json
- data/rf_demo.json

Check how the model, features, snapshots, and predictions are currently generated.

Important:
- The model is a binary classifier: 1 = eventual race winner, 0 = not eventual race winner.
- Preserve the existing training and testing split.
- Preserve the existing five input features.
- Use the same selected race/lap snapshot for the individual tree trace, forest aggregation, and final prediction.
- Never combine a tree prediction from one lap with a forest prediction averaged across the entire race.
- The current demo data contains only four actual trees, while the full model has 300 trees. Do not pretend those four trees represent all 300.
- If the full trained model is not currently serialized, implement a reliable way to save and load it using joblib, and export the actual tree structures needed for browser visualization.
- Ensure all 300 trees are accessible without retraining the model every time the website loads.
- If the available data cannot support a requested visualization, report the limitation instead of fabricating a result.

## 4. Important evaluation correction

Inspect the existing race-level accuracy calculation.

Do not present an average across every lap of a race as a genuine real-time prediction. That calculation includes hindsight information from later laps.

Use a consistent fixed-lap snapshot for race-level evaluation, or clearly label any all-lap average as a retrospective summary.

Do not silently change the model's underlying training objective.

## 5. UI and user experience
The interface should look like a professional motorsport analytics dashboard.

Use:
- Dark PIT WALL theme.
- Clear numbered prediction stages.
- Interactive dropdowns.
- Visual decision-tree paths.
- Probability bars.
- Cards for model metrics.
- Clear WIN / NOT WIN result indicators.
- Helpful tooltips or explanations.
- Responsive desktop and mobile layouts.

The page should visually communicate this workflow:

INPUT DATA → INDIVIDUAL TREE → RANDOM FOREST (300 TREES) → FINAL CLASSIFICATION → MODEL EVALUATION

Keep the interface clean and educational. Avoid overcrowding it with technical information.

## 6. Final verification
Before finishing:
1. Verify that the selected race, lap, and driver are connected to real data.
2. Verify that the selected individual tree is from the actual trained model.
3. Verify that all 300 tree predictions are used in forest aggregation.
4. Verify that the individual tree and forest predictions use the same input snapshot.
5. Verify that the displayed final classification matches the actual model output.
6. Verify that evaluation metrics come from the held-out test dataset.
7. Test changing the race, lap, driver, and tree selectors.
8. Ensure existing website functionality remains unaffected.

## 7. Final report
After implementation, provide:
- Files created or modified.
- How the model is loaded.
- How individual tree predictions are obtained.
- How the 300-tree aggregation works.
- How evaluation metrics are calculated.
- Any limitations or missing data.

**Final objective:** Build an interactive, educational Random Forest Explorer where visitors can understand how one decision tree makes a prediction, how 300 trees combine their predictions, and how the final classification is evaluated – using the actual trained PIT WALL model and real Formula 1 data.