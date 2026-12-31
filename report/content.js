// Body of the final report. Every number comes from output/reports/*.json or runs/*.
module.exports = ({ P, H1, H2, H3, B, N, figure, table, Paragraph, TextRun, path, ROOT }) => {
  const body = [];
  const add = (...xs) => xs.forEach(x => Array.isArray(x) ? body.push(...x) : body.push(x));
  const F = f => path.join(ROOT, 'report/figures', f);
  const O = f => path.join(ROOT, 'output/figures', f);
  const W2 = [3360, 1500, 1500, 1500, 1500];

  // =====================================================================
  add(H1('1. Introduction'));
  add(H2('1.1 Context and Motivation'));
  add(P('Acute leukaemias are cancers of the blood-forming cells in which immature white blood cells, called blasts, multiply in the bone marrow and spill into the blood. Acute lymphoblastic leukaemia (ALL) is the most common cancer in children, while acute myeloid leukaemia (AML) dominates in adults. Both are first suspected from a stained blood or bone-marrow smear, where a trained haematologist recognises blasts by their size, the shape and texture of the nucleus, and the amount and colour of the cytoplasm. Confirmatory tests such as flow cytometry and genetics follow, but the morphological reading is the step that triggers them.'));
  add(P('This reading is hard. Healthy precursor cells, called haematogones, can look very similar to B-ALL blasts; readers disagree on borderline cells; and the skill takes years to acquire. In hospitals and regional centres where haematologists are scarce, a tool that localises white blood cells (WBC) on a smear and flags the suspicious ones for review could shorten the screening step and help prioritise expert time.'));
  add(P('Deep learning can classify blood cells well when tens of thousands of expert-labelled images are available. Such labels are expensive in medicine, and each new microscope, camera, staining protocol or disease subtype changes the appearance of the images, so a model trained in one laboratory often degrades in another. This project therefore asks how far a system can go when it learns from **only a handful of labelled examples per cell type**, using vision-only foundation models pre-trained without labels, and how well it holds up on images from other sources.'));
  add(P('The work is a research prototype that supports screening. It is not a diagnostic tool, it has not been validated clinically, and none of the results below should be read as clinical performance.'));
  add(H2('1.2 Contributions'));
  add(B('A reproducible pipeline that combines a YOLO white-blood-cell detector with a DINOv2 foundation model and four few-shot adapters (cosine prototype, linear head, Prototypical Network projection and LoRA), and an evaluation of the example-based detector DE-ViT on both detection and classification.'));
  add(B('A locked, paired evaluation protocol with 300 support trials per label budget, patient-independent splits, patient-level confidence intervals and explicit rules for test-set reuse.'));
  add(B('A cell-isolation step that makes stain normalisation work on bright-background smears, and a size-only control that shows how much of that result is explained by cell size.'));
  add(B('A test on 27 previously unused patients, which shows that a model tuned on the development data does not generalise because it relies on cell size, and a few-label adaptation recipe that recovers performance on a new source.'));
  add(B('A local web prototype with measured confidence and Integrated-Gradients heatmaps, and open-source code that runs on a single consumer GPU.'));
  add(H2('1.3 Report Structure'));
  add(P('Section 2 reviews the background and related work. Section 3 states the objectives and expected outcomes from the proposal. Section 4 analyses the requirements on data, evaluation protocol and prototype, including use cases. Section 5 describes the methods, the system architecture and the evaluation protocol. Section 6 reports the results: detection, few-shot and full-data classification, self-supervised adaptation, stain normalisation and cross-source tests, the size shortcut on new patients, few-label adaptation, DE-ViT and the prototype. Section 7 discusses validity, limitations and ethics, and ends with the difficulties met. Section 8 lists future work and Section 9 concludes. The appendix describes how to reproduce every result.'));

  // =====================================================================
  add(H1('2. Background and Related Work'));
  add(H2('2.1 Leukaemia Morphology and Public Datasets'));
  add(P('In a Wright- or May-Grünwald-Giemsa-stained smear, red cells appear pink and without a nucleus, while white cells have a nucleus stained purple to blue. Blasts are typically larger than mature lymphocytes, with a high nucleus-to-cytoplasm ratio, fine open chromatin and visible nucleoli; myeloblasts often show more cytoplasm and sometimes granules or Auer rods. Haematogones, the normal B-cell precursors of the C-NMC dataset, overlap strongly with B-ALL blasts, which is why that dataset is considered difficult even for experts.'));
  add(P('Several public datasets exist. C-NMC 2019 [1] provides segmented single-cell images of B-ALL blasts and normal precursors from 118 subjects, with subject identifiers in the file names, and was the basis of an ISBI 2019 challenge. AML-Cytomorphology_LMU [2] contains 18,365 single-cell images from 100 AML patients and 100 controls in 15 morphological classes, acquired with a different microscope and kept on the original smear background. BCCD [3] provides 364 smear images with boxes for red cells, white cells and platelets, but no disease labels. No public dataset combines smears, boxes and a disease label for every cell, which shapes the design of this project (Section 4.1).'));
  add(H2('2.2 Few-shot Learning'));
  add(P('Few-shot learning studies models that adapt to a task from K labelled examples per class, the *support set*, and are evaluated on unseen *query* examples. Metric-based methods embed images and compare them with class representatives: Prototypical Networks [6] classify a query by its distance to the mean embedding of each class and learn the embedding episodically. With strong pre-trained features, simple baselines such as nearest class mean or a linear classifier on frozen features are often as good as specialised meta-learning methods, which is why they are included here as controls. Because the supports are random, results vary strongly between draws, so few-shot evaluations average over many support trials.'));
  add(H2('2.3 Vision Foundation Models and Parameter-efficient Fine-tuning'));
  add(P('DINOv2 [5] is a family of Vision Transformers trained by self-distillation on 142 million curated natural images, without labels or text. Its embeddings transfer well to new domains with a linear classifier, and it can be adapted further by continued self-supervised training on unlabelled domain images. Fully fine-tuning such a model on a few examples overfits quickly; parameter-efficient methods such as LoRA [7] instead learn a low-rank update of selected weight matrices, W + BA with B initialised to zero, so the adapted model starts identical to the pre-trained one and only a few thousand parameters are trained.'));
  add(H2('2.4 Object Detection with Few Examples'));
  add(P('YOLO detectors [4] are one-stage convolutional detectors that predict boxes and classes on a grid; small variants such as YOLO11n train in minutes and can be fine-tuned from generic COCO weights. Example-based open-set detectors such as DE-ViT [8] avoid training on the target classes: they build a prototype for each class from a few example boxes using DINOv2 patch features, and a region classifier trained on natural-image classes compares proposals with these prototypes.'));
  add(H2('2.5 Stain Variation and Shortcut Learning'));
  add(P('Colour differences between laboratories are a major source of domain shift in pathology images. Reinhard colour transfer [9] matches the per-channel mean and standard deviation of an image in a perceptual colour space to a reference; stain-specific methods separate haematoxylin and eosin components. Colour augmentation instead teaches the model to ignore colour changes. A related risk is *shortcut learning*: a model can reach high accuracy on its development data by exploiting a cue that correlates with the label there but not elsewhere, such as image size, acquisition device or background. Such shortcuts only appear when the model is tested on data where the correlation changes, which motivates the size-only control and the new-patient test in this work.'));
  add(H2('2.6 Explanations and Calibration'));
  add(P('Gradient-based attribution methods highlight the pixels that most affect a prediction. Integrated Gradients [10] integrates the gradient along a straight path from a baseline image to the input and satisfies completeness: the attributions sum to the difference in output between input and baseline. The choice of baseline matters, because pixels equal to the baseline receive no attribution. A classifier is *calibrated* when its stated confidence matches its observed accuracy; modern neural networks are often over-confident, and temperature scaling [11] is a common one-parameter correction measured with the expected calibration error (ECE).'));

  // =====================================================================
  add(H1('3. Objectives'));
  add(H2('3.1 Research Questions'));
  add(N('Can a detector localise white blood cells in smear images from a small number of annotated boxes?'));
  add(N('How many labelled cells per class does a self-supervised vision foundation model (DINOv2) need to separate leukaemic blasts from normal cells?'));
  add(N('Which adaptation works best with few labels: a cosine prototype, a linear head, Prototypical Networks, LoRA fine-tuning, or the example-based detector DE-ViT?'));
  add(N('Does continued self-supervised training on unlabelled blood-cell images improve the foundation model?'));
  add(N('Do stain normalisation and colour augmentation help when the model is trained on one dataset and tested on another?'));
  add(H2('3.2 Expected Outcomes'));
  add(P('The proposal committed to the outcomes in Table 1. The last column points to where this report addresses each of them.'));
  add(table(['Expected outcome (proposal)', 'Status', 'Section'], [
    ['Prototype that classifies cells as normal or abnormal with a confidence score', 'Done; confidence measured', '6.10'],
    ['Heatmaps showing which part of the cell the model relied on', 'Done (Integrated Gradients)', '6.10'],
    ['Open-source code and a standard evaluation protocol', 'Done (protocol v1.0 and v1.1)', '5.5, App. B'],
    ['Report on how many examples the system needs', 'Done (1 to 400 per class)', '6.2'],
    ['Report on robustness to other sources', 'Done (AML, new patients)', '6.5-6.8'],
    ['Optional: scan a smear and mark suspicious cells', 'Demonstrated, not validated', '6.10'],
  ], [4900, 2700, 1760], 'Expected outcomes and where they are addressed'));

  // =====================================================================
  add(H1('4. Requirements Analysis'));
  add(H2('4.1 Data Requirements'));
  add(P('The task needs three kinds of data: single-cell images with a normal/abnormal label and a patient identifier, so that splits can be patient-independent; smear images with WBC boxes, for detection; and an independent source for cross-source tests. Because no dataset provides smears with boxes **and** a disease label per cell, detection and classification are evaluated separately. Table 2 lists the datasets after auditing.'));
  add(table(['Dataset', 'Role', 'Train', 'Validation', 'Test'], [
    ['C-NMC 2019 [1]', 'Single-cell B-ALL vs normal (hem), with patient IDs', '3,455', '3,554', '3,548'],
    ['C-NMC preliminary test [1]', 'Untouched hold-out, 27 new patients (protocol v1.1)', '-', '-', '1,820'],
    ['AML-Cytomorphology [2]', 'Cross-source stress test: lymphocyte (LYT) vs myeloblast (MYO)', '-', '-', '7,205'],
    ['BCCD [3]', 'WBC detection (boxes, no disease labels)', '205', '87', '72'],
  ], [2300, 3900, 900, 1100, 1160], 'Datasets and the number of images retained after auditing'));
  add(P('C-NMC folds 0, 1 and 2 are used as train, validation and test. Table 3 shows the class and patient counts. Validation contains only three normal patients, which later proved too few for reliable model selection and motivated protocol v1.1 (Section 5.5).'));
  add(table(['C-NMC split', 'Normal images', 'ALL images', 'Normal patients', 'ALL patients'], [
    ['Train (fold 0)', '1,129', '2,326', '9', '19'], ['Validation (fold 1)', '1,157', '2,397', '3', '11'],
    ['Test (fold 2)', '1,091', '2,457', '14', '17'], ['Preliminary test', '648*', '1,172*', '15*', '12*'],
  ], [2760, 1650, 1650, 1650, 1650], 'C-NMC class and patient counts (*after removing one subject, Section 5.5)'));
  add(P('AML differs from C-NMC in laboratory, microscope, background (a bright smear with red cells instead of black) and disease lineage (myeloid instead of B-lymphoid). The binary task LYT versus MYO is therefore a stress test of the whole pipeline, not external validation of B-ALL detection. BCCD and AML have no patient identifiers, so their splits are image-level. Figure 1 shows examples of each source.'));
  add(figure(F('datasets_en.png'), 'Examples from the three sources: C-NMC (segmented on black), AML (bright smear background) and BCCD (smear with a WBC box)'));
  add(H2('4.2 Functional Requirements'));
  add(table(['ID', 'Requirement'], [
    ['FR1', 'Detect white blood cells in a smear image and return their boxes and detection confidence.'],
    ['FR2', 'Classify a single-cell image as normal or abnormal and return the probability of abnormality.'],
    ['FR3', 'Report a confidence for each prediction together with its known reliability.'],
    ['FR4', 'Return a heatmap of the pixels that drove each prediction.'],
    ['FR5', 'Let the user choose between the classifiers (LoRA, ProtoNet, cosine baseline).'],
    ['FR6', 'Accept bright-field images from other sources by isolating the cell from its background.'],
    ['FR7', 'Warn when an input lies outside the conditions seen in training (cell size).'],
  ], [900, 8460], 'Functional requirements of the prototype'));
  add(H2('4.3 Non-functional Requirements'));
  add(table(['ID', 'Requirement'], [
    ['NFR1', 'Run on a single consumer GPU (8 GB) and answer within about one second per cell.'],
    ['NFR2', 'Be reproducible: fixed seeds, pinned model revisions, hash-locked data manifests and configurations.'],
    ['NFR3', 'Never use test or external data for training, model selection or threshold choice.'],
    ['NFR4', 'Keep patient data out of version control; release only code, configuration and aggregate results.'],
    ['NFR5', 'State on screen that the system is a research prototype and not a diagnostic device.'],
  ], [900, 8460], 'Non-functional requirements'));
  add(H2('4.4 Use Cases'));
  add(P('Figure 2 shows the use cases of the prototype. The main actor is a researcher or clinician who explores predictions; the models act as a secondary actor.'));
  add(figure(F('usecase_en.png'), 'Use-case diagram of the screening prototype', 5.8));
  add(H3('4.4.1 Classify a single-cell image'));
  add(table(['Field', 'Description'], [
    ['Actor', 'Researcher or clinician'],
    ['Precondition', 'The local server is running and the models are loaded on the GPU.'],
    ['Main flow', '1. The user selects "single cell", a classifier and an image file. 2. The system detects whether the background is bright; if so it isolates the cell. 3. It normalises colour, encodes the cell with DINOv2 and applies the classifier. 4. It shows the label, probability, confidence, size warning and heatmap.'],
    ['Alternative flow', 'No stained cell is found: the system returns an error message instead of a prediction.'],
    ['Postcondition', 'Nothing is stored; uploads are kept in memory only.'],
  ], [2000, 7360], 'Use-case specification: classify a single-cell image'));
  add(H3('4.4.2 Analyse a smear image'));
  add(table(['Field', 'Description'], [
    ['Actor', 'Researcher or clinician'],
    ['Precondition', 'As above.'],
    ['Main flow', '1. The user selects "smear" and uploads an image. 2. YOLO detects up to ten WBC at confidence 0.25. 3. Each box is cropped with 1.9x context and classified as in 4.4.1. 4. The page shows the annotated smear and one result card per cell.'],
    ['Alternative flow', 'No WBC is detected: the page says so.'],
    ['Limitation', 'Disease predictions on smears are not validated (no per-cell disease labels exist).'],
  ], [2000, 7360], 'Use-case specification: analyse a smear image'));
  add(H2('4.5 Evaluation Protocol Requirements'));
  add(B('**Paired few-shot trials.** Supports are drawn from the training split only, 300 seeded trials for K = 1, 5, 10 and 20 images per class, nested across K and patient-balanced. Every method sees exactly the same supports and queries.'));
  add(B('**Locked decisions.** The threshold is fixed at 0.5. Hyper-parameters and checkpoints are chosen on validation (v1.0) or on patient-grouped out-of-fold scores (v1.1), then hash-locked before any test data are read.'));
  add(B('**Metrics.** Macro-F1 (primary), sensitivity, specificity, AUROC and AUPRC for classification; COCO AP50 and AP50-95, plus TP/FP/FN at confidence 0.25 and IoU 0.5, for detection.'));
  add(B('**Uncertainty.** Mean and standard deviation over support trials, and a stratified patient bootstrap (2,000 replicates) for C-NMC confidence intervals.'));
  add(B('**Honest reuse.** A test set that has been looked at before is reported as a follow-up, not as a blind test.'));

  // =====================================================================
  add(H1('5. Methodology'));
  add(H2('5.1 Tools and Techniques'));
  add(H3('5.1.1 YOLO detector'));
  add(P('Ultralytics YOLO11n [4] (2.6 M parameters), initialised from generic COCO weights, detects a single WBC class at 640 px. Two schedules are compared: a short one (15 epochs, last checkpoint, no validation during training) used for the paired comparison with DE-ViT, and a long one (up to 100 epochs, patience 20, checkpoint chosen on validation fitness). Few-shot detectors use exactly K images containing exactly K WBC boxes.'));
  add(H3('5.1.2 DINOv2 backbone and four classifiers'));
  add(P('DINOv2 ViT-S/14 [5] (22 M parameters, pinned revision) encodes each cell, resized with its aspect ratio kept and padded to 224 x 224, into the L2-normalised class token f(x) of 384 dimensions. Four classifiers use it:'));
  add(B('**Cosine prototype.** The class centre c_k is the normalised mean of the support embeddings; the logits are the cosine similarities f(x)·c_k.'));
  add(B('**Linear head.** A two-class linear layer initialised at 10·c_k and trained with class-weighted cross-entropy on the frozen embeddings.'));
  add(B('**Prototypical Network projection.** A residual projection g(z) = normalise(z + 0.1·MLP(z)), MLP 384-256-384 (64 hidden units in the few-shot setting), trained episodically: each minibatch acts as queries against support cells drawn from the rest of the training set, with logits equal to minus ten times the squared Euclidean distance to the class means.'));
  add(B('**LoRA + linear head.** Rank-8, alpha-16 adapters on the query and value projections of the last four transformer blocks (rank 4 on the last block in the few-shot setting). The other weights stay frozen; the input of the first adapted block is cached once and verified to reproduce the full forward pass within 1e-5.'));
  add(H3('5.1.3 Continued self-supervised learning'));
  add(P('To adapt the backbone without labels, the full student network is trained further on the 3,455 unlabelled C-NMC training images with three objectives from DINOv2 [5]: the DINO cross-view loss between two 224 px global and four 98 px local crops, an iBOT-style loss predicting the teacher distribution of 40% masked patches, and the KoLeo regulariser that spreads the embeddings. The teacher is an exponential moving average of the student (momentum 0.996 to 1). Training ran for 10 epochs (540 updates) in bfloat16 with an effective batch of 64.'));
  add(H3('5.1.4 DE-ViT'));
  add(P('DE-ViT [8] is used with its official ViT-S/14 checkpoint, its COCO-trained region proposal network and its 80 auxiliary COCO prototypes, without any fine-tuning. For WBC detection, the WBC prototype is the mean of the patch features inside the K support boxes. For classification, a hem and an ALL prototype are built from the masks of the K support cells, and an image is scored by p(ALL) = s_ALL / (s_ALL + s_hem), where s is the highest detection score of each class.'));
  add(H3('5.1.5 Colour normalisation and augmentation'));
  add(P('Reinhard transfer [9] converts an image to CIELAB and maps the mean and standard deviation of its foreground pixels, channel by channel, to a reference: l\' = (l - μ_img)·σ_ref/σ_img + μ_ref. The reference is the equal-weight average of the foreground statistics of the 3,455 training images (labels unused). Colour augmentation produces three extra views per training image with brightness and contrast in [0.85, 1.15], saturation in [0.8, 1.2] and a hue shift of up to 5 units, seeded by the sample identifier.'));
  add(H3('5.1.6 Cell isolation'));
  add(P('The original foreground mask was "any pixel with max(R, G, B) > 15", which is correct for C-NMC but not for bright smears. A cell-isolation step was therefore added for bright-field images (Algorithm 1). Its two constants were chosen among eleven candidates on BCCD train crops by the box IoU between the mask and the annotated WBC box, and then checked on BCCD validation crops.'));
  add(table(['Step', 'Operation'], [
    ['1', 'Compute the score s = clip(B - G, 0, 255), smoothed with a 5 x 5 Gaussian; nuclei score high, red cells and plasma near zero.'],
    ['2', 'Threshold s with Otsu\'s method and take connected components.'],
    ['3', 'Pick the component that maximises area x exp(-(d/0.22)^2), d being its distance to the image centre over the image side; add nearby nucleus lobes.'],
    ['4', 'Take the convex hull of the nucleus; radius r = sqrt(area/π).'],
    ['5', 'Apply a second Otsu threshold to the pixels below the first one to find cytoplasm, within 0.8 r of the hull.'],
    ['6', 'Morphological opening (radius 0.15 r), keep the region touching the hull, fill holes, set everything else to black.'],
  ], [900, 8460], 'Algorithm 1: isolation of the central stained cell'));
  add(P('The final method reaches a mean box IoU of 0.792 on both BCCD train (194 crops) and validation (85 crops), with IoU of at least 0.5 on 98.8% of validation crops. No AML label or AML score was used to choose it. Figure 3 shows examples.'));
  add(figure(F('segmentation_en.png'), 'Cell isolation on BCCD validation crops (top) and the isolated cells (bottom); the last example keeps part of an adjacent red cell'));
  add(H3('5.1.7 Explanations and confidence'));
  add(P('Heatmaps use Integrated Gradients [10] with an all-black baseline x\': A_i = (x_i - x\'_i)·mean over α of ∂F(x\' + α(x - x\'))/∂x_i, with 16 steps. Pixels identical to the black background receive exactly zero attribution. Confidence is max(p, 1 - p). Calibration is measured with the expected calibration error over 15 confidence bins, ECE = Σ_b (n_b/n)·|accuracy_b - confidence_b|, and temperature scaling divides the logits by a single scalar T fitted by negative log-likelihood.'));
  add(H2('5.2 System Architecture'));
  add(P('Figure 4 shows the pipeline. A smear image goes through the YOLO detector; each WBC is cropped with context, isolated from the background, colour-normalised and encoded by DINOv2. Single-cell images enter directly. The classifier returns a probability, a confidence and a heatmap. DE-ViT and the self-supervised backbone are alternative branches evaluated in the same protocol.'));
  add(figure(O('system_architecture.png'), 'System architecture of the prototype and the evaluated alternatives'));
  add(H2('5.3 Data Preparation'));
  add(N('**Download and integrity.** Public archives are downloaded from pinned versions, and the SHA-256 of every archive and image is recorded.'));
  add(N('**Audit.** Every image is decoded; label folders are checked against file names; image size, file hash, pixel hash and a 64-bit difference hash are stored.'));
  add(N('**Duplicates.** Exact pixel duplicates are kept once, with priority external test > test > validation > train; groups with conflicting labels are removed. Near-duplicates by difference hash are only flagged for review, because many different cells on a black background have similar hashes.'));
  add(N('**Splits and episodes.** C-NMC folds become train, validation and test after checking that no patient crosses splits. 300 support trials per K are drawn by patient round-robin sampling without replacement, nested across K.'));
  add(N('**Lock.** Manifests, splits, episodes and configuration are hashed into a lock file; every runner refuses to start if any of them changes.'));
  add(H2('5.4 Training Configuration'));
  add(table(['Setting', 'Few-shot (v1.0)', 'Full data (v1.0)', 'Protocol v1.1'], [
    ['Labelled training cells', '2K per trial', '3,455', '~4,200 per fold'],
    ['Linear head', '15 Adam steps, LR 5e-3', 'AdamW, LR 1e-3, ≤80 epochs', '-'],
    ['ProtoNet projection', '40 steps, hidden 64', 'Hidden 256, 32 support/class', '-'],
    ['LoRA', 'Rank 4, last block, 15 steps', 'Rank 8, last 4 blocks, LR 2e-4', 'Rank 8, last 4 blocks'],
    ['Augmentation', 'One flipped view (ProtoNet)', 'Reinhard + 4 colour views', 'Reinhard + 8 rotations/flips'],
    ['Model selection', 'Fixed steps', 'Validation macro-F1, patience 15', 'Inner patient split, patience 15'],
    ['Seeds', 'Trial seeds 0-299', '3 seeds', 'One per fold'],
  ], [2560, 2200, 2400, 2200], 'Training configuration of the classifiers'));
  add(H2('5.5 Evaluation Protocol Versions'));
  add(P('**Protocol v1.0** selects on C-NMC validation and reports C-NMC test and AML. **Protocol v1.1** was introduced because validation holds only three normal patients. It pools train and validation (7,009 cells, 12 normal and 30 ALL patients), creates five patient-grouped folds and, inside each, a further patient-grouped split for early stopping, so that every out-of-fold score comes from a model that never saw that patient. The ensemble calibration (Platt scaling) and the decision threshold (0.52) are chosen on these out-of-fold scores. All weights and choices are then hash-locked, and the C-NMC preliminary test is opened once.'));
  add(P('Before reading the preliminary-test labels, its images were compared with all manifest images by pixel hash. Six images of subject 55 were exact copies of validation images of patient 51, so the whole subject (47 images) was removed, leaving 1,820 images from 27 subjects.'));

  // =====================================================================
  add(H1('6. Results'));
  add(H2('6.1 White Blood Cell Detection'));
  add(P('Table 10 reports detection on BCCD test as the number of annotated images grows, for DE-ViT and for YOLO trained on the same images with the short schedule. DE-ViT, which needs no training, is better below 20 images; YOLO overtakes it at 20 images, with a large variance between support draws.'));
  add(table(['Annotated images', 'DE-ViT AP50', 'DE-ViT AP50-95', 'YOLO11n AP50', 'YOLO11n AP50-95'], [
    ['1', '44.85 ± 7.69', '24.52 ± 4.46', '0.68 ± 0.04', '0.18 ± 0.01'],
    ['5', '47.96 ± 4.20', '26.56 ± 2.41', '17.93 ± 12.89', '8.45 ± 6.89'],
    ['10', '48.21 ± 2.92', '26.88 ± 1.62', '30.33 ± 24.01', '15.06 ± 13.50'],
    ['20', '48.17 ± 1.64', '26.99 ± 0.97', '66.29 ± 17.51', '37.47 ± 13.46'],
  ], [2160, 1800, 1800, 1800, 1800], 'WBC detection on BCCD test (72 images, 71 WBC), %, mean ± SD over 30 paired trials'));
  add(P('The spread between support draws is large for YOLO with the short schedule. At 20 images its AP50 ranges from 29.1% to 91.8% over the 30 trials (bootstrap 95% interval of the mean 59.9-72.4%), and at 5 and 10 images some draws stay below 1%. DE-ViT varies much less once it has 5 or more examples (40.5-57.9% at 5 images, 43.1-50.4% at 20).'));
  add(P('The training schedule matters more than the label count (Table 11, Figure 5). Training the same 20 images for up to 100 epochs with validation-based checkpoint selection raises AP50 from 66.29% to 96.66%, close to full supervision with 205 images (98.48%). DE-ViT detects almost every WBC but produces about 830 false boxes on red cells at confidence 0.25 (Figure 6).'));
  add(table(['Configuration', 'Train images', 'Validation AP50', 'Test AP50', 'Test AP50-95', 'Test FP / FN'], [
    ['YOLO11n, 15 epochs, last checkpoint', '20', '-', '66.29%', '37.47%', '102.8 / 23.5'],
    ['YOLO11n, ≤100 epochs, best on validation', '20', '99.30%', '96.66%', '71.39%', '10.6 / 0.2'],
    ['YOLO11n, full training set', '205', '99.37%', '98.48%', '75.40%', '9.0 / 0.0'],
    ['DE-ViT, 20-shot prototype', '20', '-', '48.17%', '26.99%', '832.4 / 0.2'],
  ], [3160, 1100, 1300, 1200, 1300, 1300], 'Effect of the training schedule (15-epoch and DE-ViT rows: 30 trials; ≤100-epoch row: 5 trials)'));
  add(P('Repeating the training on the same support images shows a second source of variance. DE-ViT, which trains nothing, gives the same AP50 within 0.5 points, but YOLO trained for 15 epochs on the same images can differ by more than 10 points, while YOLO trained on the full set is reproducible. With a few images and a short schedule, small numerical differences on the GPU change the result about as much as the choice of support images, so the short-schedule YOLO numbers should be read as a distribution, not as a single value.'));
  add(figure(F('detection_en.png'), 'Left: AP50 by number of annotated images. Right: YOLO11n with a short schedule, a long schedule and full supervision'));
  add(figure(F('detection_errors_en.png'), 'Worst detection errors at 20 shots, trial 0 (green: ground truth, red: predictions with confidence of at least 0.25)', 6.0));
  add(H2('6.2 How Many Labels Are Needed'));
  add(P('Table 12 and Figure 7 report the four classifiers with 1 to 20 labelled cells per class over 300 paired trials. On validation, used for development, the learned classifiers gain 1 to 1.5 points over the cosine prototype at 20 shots; on the locked test the gain is 2 to 3 points. The three learned methods are within one point of each other, and LoRA gives no clear advantage over a linear head at this budget.'));
  add(table(['Method', '1-shot', '5-shot', '10-shot', '20-shot'], [
    ['Validation: cosine prototype', '47.23 ± 13.98', '56.03 ± 11.47', '60.56 ± 10.34', '64.74 ± 7.97'],
    ['Validation: linear head', '47.01 ± 13.79', '57.55 ± 10.94', '62.09 ± 9.06', '66.08 ± 6.92'],
    ['Validation: ProtoNet projection', '47.22 ± 13.77', '57.25 ± 11.25', '61.96 ± 9.81', '66.20 ± 7.59'],
    ['Validation: LoRA + head', '46.94 ± 13.81', '57.70 ± 10.49', '61.87 ± 8.62', '65.55 ± 6.68'],
    ['Test: cosine prototype', '45.25 ± 10.61', '52.27 ± 7.29', '55.26 ± 6.40', '58.11 ± 5.05'],
    ['Test: linear head', '45.11 ± 10.56', '53.90 ± 6.80', '57.61 ± 5.70', '61.26 ± 4.23'],
    ['Test: ProtoNet projection', '45.31 ± 10.44', '53.50 ± 6.94', '56.97 ± 6.01', '60.36 ± 4.68'],
    ['Test: LoRA + head', '45.07 ± 10.74', '54.00 ± 6.71', '57.71 ± 5.58', '61.24 ± 4.19'],
  ], W2, 'Few-shot macro-F1 (%) on C-NMC, mean ± SD over 300 support trials'));
  add(figure(F('fewshot_en.png'), 'Few-shot macro-F1 on C-NMC validation (left) and on the locked test (right), mean ± SD over 300 trials'));
  add(P('Extending the support beyond 20 cells (Table 13) shows how slowly the curve rises with a frozen backbone: about 400 cells per class are needed to reach 71% on C-NMC test. The standard deviation also shrinks with K, so large budgets mainly make results more predictable.'));
  add(table(['Labelled cells per class', 'C-NMC validation', 'C-NMC test', 'AML (cell isolated)'], [
    ['1', '47.52 ± 13.78', '45.58 ± 10.59', '51.21 ± 11.94'], ['5', '58.28 ± 10.99', '54.54 ± 6.90', '54.00 ± 10.28'],
    ['10', '62.92 ± 8.99', '58.53 ± 5.63', '56.95 ± 10.07'], ['20', '66.70 ± 6.83', '62.08 ± 4.15', '59.21 ± 8.98'],
    ['50', '70.28 ± 4.41', '65.86 ± 2.70', '61.68 ± 8.32'], ['100', '72.28 ± 2.97', '68.19 ± 1.75', '63.27 ± 6.93'],
    ['200', '74.56 ± 1.98', '69.90 ± 1.19', '65.95 ± 5.54'], ['400', '78.23 ± 1.18', '71.39 ± 0.83', '70.19 ± 3.97'],
  ], [2760, 2200, 2200, 2200], 'Label-budget curve: linear head on frozen DINOv2 (Reinhard + augmentation), macro-F1 (%), 300 nested trials'));
  add(H2('6.3 Classification with the Full Training Set'));
  add(P('With all 3,455 labelled training cells (Table 14), LoRA on the last four blocks is the best model on C-NMC test (75.26 ± 0.57% over three seeds). All methods have high sensitivity but specificity near 55%, so they over-call normal cells as abnormal. Across the four colour settings, LoRA lies between 74.65% (no colour processing) and 76.26% (augmentation only), always 3 to 5 points above the linear head trained on the same images. The LoRA advantage on C-NMC is therefore stable across seeds and colour settings. Figure 8 shows the validation curves: LoRA and ProtoNet reach their best validation score within the first four epochs and then fluctuate, a sign of overfitting that motivated the rotation augmentation of protocol v1.1.'));
  add(table(['Method', 'Validation F1', 'Test F1', 'Test sensitivity', 'Test specificity', 'Test AUROC'], [
    ['Cosine prototype', '78.77%', '64.14%', '79.1%', '48.9%', '67.6%'],
    ['Linear head', '83.95%', '71.14%', '85.7%', '55.1%', '77.3%'],
    ['ProtoNet projection', '83.76%', '71.15%', '86.7%', '53.8%', '78.2%'],
    ['LoRA last 4 blocks + head', '85.50%', '75.26%', '90.4%', '57.3%', '82.1%'],
  ], [2360, 1400, 1300, 1450, 1450, 1400], 'Full-data classification on C-NMC (Reinhard + colour augmentation, 3-seed means; cosine is deterministic)'));
  add(figure(F('full_training_en.png'), 'Validation macro-F1 per epoch when training on all 3,455 C-NMC cells (seed 20261115)', 5.6));
  add(H2('6.4 Self-supervised Adaptation of DINOv2'));
  add(P('Continued self-supervised training changed the backbone and did not collapse (the embedding spread and effective rank increased), but it lowered few-shot performance at 5 shots and above (Table 15, Figure 9). The original backbone is therefore kept. A likely cause is a mismatch between the tight foreground crops used during self-supervised training and the padded full frames used at inference; with only 3,455 images, the objective may also mostly fit nuisance variation.'));
  add(table(['Backbone (frozen cosine prototype)', '1-shot', '5-shot', '10-shot', '20-shot'], [
    ['Original DINOv2-S/14', '47.23 ± 13.98', '56.03 ± 11.47', '60.56 ± 10.34', '64.74 ± 7.97'],
    ['SSL, epoch 5', '48.04 ± 13.54', '55.67 ± 11.69', '59.36 ± 10.72', '62.98 ± 8.30'],
    ['SSL, epoch 10', '48.17 ± 13.13', '55.75 ± 11.45', '59.49 ± 10.43', '63.12 ± 8.16'],
  ], W2, 'Continued self-supervised learning, C-NMC validation macro-F1 (%), 300 trials'));
  add(figure(F('ssl_en.png'), 'Self-supervised objectives during training (left) and few-shot validation macro-F1 of each backbone (right)'));
  add(H2('6.5 Stain Normalisation and Colour Augmentation'));
  add(P('On C-NMC validation, Reinhard normalisation and colour augmentation each add less than one point (Table 16, Figure 10). On a patient-disjoint development split, the configuration chosen on the selection patients (both) gains only 0.05 points on the evaluation patients. This is expected: C-NMC images are already stain-normalised at the source.'));
  add(table(['Configuration', '1-shot', '5-shot', '10-shot', '20-shot'], [
    ['Original', '47.23 ± 13.98', '56.03 ± 11.47', '60.56 ± 10.34', '64.74 ± 7.96'],
    ['+ colour augmentation', '47.21 ± 14.02', '56.22 ± 11.58', '60.83 ± 10.30', '65.15 ± 7.94'],
    ['+ Reinhard', '47.59 ± 13.84', '56.17 ± 11.61', '61.05 ± 10.56', '65.23 ± 8.07'],
    ['+ Reinhard + augmentation', '47.69 ± 13.91', '56.39 ± 11.66', '61.32 ± 10.51', '65.53 ± 8.06'],
  ], W2, 'Colour ablation, C-NMC validation macro-F1 (%), frozen cosine prototype, 300 trials'));
  add(figure(F('stain_ablation_en.png'), 'Colour ablation on C-NMC validation (left) and on a patient-disjoint development split at 20 shots (right)'));
  add(H2('6.6 Cross-source Test and the Preprocessing Fault'));
  add(P('With a Reinhard foreground mask that keeps every non-black pixel, AML macro-F1 is about 36% for the linear head and ProtoNet, the score of a classifier that calls every cell normal: the head detects 17 of 3,268 myeloblasts. The mask covers the whole bright AML image (median 100% of pixels against 16% on C-NMC), so the transfer darkens plasma and red cells into a uniform purple (Figure 11). Without Reinhard the result is the same, because the models have never seen a bright background. Isolating the cell before normalisation fixes both problems (Table 17, Figure 12).'));
  add(figure(F('preprocessing_en.png'), 'Top: colour steps on a C-NMC cell. Middle and bottom: AML cells with the whole-image mask and after cell isolation', 6.0));
  add(table(['AML, 7,205 images, threshold 0.5', 'Whole-image mask', 'Raw image', 'Cell isolated', 'Isolated + Reinhard'], [
    ['Cosine prototype', '36.00%', '35.33%', '65.70%', '66.78%'],
    ['Linear head (3 seeds)', '35.90%', '35.33%', '72.91%', '71.64%'],
    ['ProtoNet projection (3 seeds)', '36.26%', '35.42%', '72.48%', '73.28%'],
    ['LoRA + head (3 seeds)', '52.98%', '38.38%', '78.78%', '71.33%'],
  ], [3160, 1550, 1550, 1550, 1550], 'AML macro-F1 under each preprocessing (Reinhard columns: Reinhard + augmentation training; other columns: no colour processing)'));
  add(P('LoRA behaves differently from the frozen-backbone methods. It is the only method that recovers partly with the whole-image mask (52.98%) and the raw image (38.38%), because fine-tuning the backbone makes it less sensitive to the background. On isolated cells without Reinhard it reaches 78.78 ± 0.26% over three seeds, the best AML score in this work. With Reinhard it is lower and unstable: 71.33% on average, with seeds ranging from 63.2% to 76.0%, so a single LoRA result on AML can be off by several points. As for the head and ProtoNet, Reinhard brings no benefit on AML once the cell is isolated.'));
  add(figure(F('aml_confusion_en.png'), 'AML confusion matrices of the linear head before and after cell isolation (same model and threshold)', 5.4));
  add(H3('6.6.1 The size-only control'));
  add(P('To test what the recovered models rely on, a logistic regression was trained on four numbers describing the cell mask only (area, its square root, height and width). It reaches 76.31% macro-F1 and 89.1% AUROC on AML. Only one deep configuration does better, LoRA without colour processing (78.78%, 2.5 points higher and with a lower AUROC of 87.7%), while a linear head retrained on crops that remove absolute size drops to 50.27% and LoRA on the same crops to 47.96% (Table 18). On AML, therefore, the models rely mainly on cell size: myeloblasts are simply larger than lymphocytes, and without size no method transfers. On C-NMC the models do learn more than size: without size the linear head still reaches 68% on the test set and LoRA 73.48%, above the size-only model (69.96%).'));
  add(table(['Control', 'C-NMC validation', 'C-NMC test', 'AML'], [
    ['Cell size only (logistic regression)', '80.43%', '69.96%', '76.31%'],
    ['Linear head, Reinhard + augmentation', '83.95%', '71.14%', '71.64%'],
    ['Linear head, size removed by cropping', '83.22%', '68.12%', '50.27%'],
    ['ProtoNet, size removed by cropping', '82.72%', '69.80%', '51.43%'],
    ['LoRA, no colour processing', '85.59%', '74.65%', '78.78%'],
    ['LoRA, Reinhard + augmentation', '85.50%', '75.26%', '71.33%'],
    ['LoRA, size removed by cropping', '84.73%', '73.48%', '47.96%'],
  ], [3960, 1800, 1800, 1800], 'Size-only control and size-invariant crops, macro-F1 (3-seed means)'));
  add(figure(F('crosssource_en.png'), 'Left: AML macro-F1 of the linear head under each preprocessing, against the size-only control. Right: label-budget curve'));
  add(H2('6.7 New Patients and the Size Shortcut (Protocol v1.1)'));
  add(P('Protocol v1.1 tested whether rotation and flip augmentation, a 5-fold patient-grouped LoRA ensemble with test-time augmentation and an RBF-SVM on multi-layer features improve the model. On out-of-fold scores (Table 19) every addition helped, and the ensemble reached 87.02%, ten points above the size-only control.'));
  add(table(['Out-of-fold, C-NMC train + validation', 'Macro-F1', 'Sensitivity', 'Specificity', 'AUROC'], [
    ['LoRA, single view', '83.89%', '90.09%', '77.30%', '90.10%'],
    ['LoRA, 8-view test-time augmentation', '85.31%', '91.64%', '78.17%', '91.21%'],
    ['Multi-layer RBF-SVM', '85.12%', '89.92%', '80.58%', '92.04%'],
    ['Ensemble, calibrated, threshold 0.52', '87.02%', '94.35%', '77.69%', '92.40%'],
    ['Cell size only', '77.65%', '81.96%', '75.20%', '84.68%'],
  ], [3560, 1450, 1450, 1450, 1450], 'Protocol v1.1 selection on patient-grouped out-of-fold scores'));
  add(P('Everything was then locked and the preliminary test was opened once (Table 20). The gains held on the previously seen test (+3.0 points) and **reversed on new patients**, where the ensemble scored 52.29% and its specificity fell to 14.5%.'));
  add(table(['Macro-F1 (patient CI95)', 'Preliminary test (new)', 'C-NMC test (seen)', 'AML (seen)'], [
    ['LoRA (v1.0)', '59.92% (52.8-64.7)', '75.97% (63.6-82.6)', '69.57%'],
    ['LoRA (v1.0) + 8-view TTA', '59.78% (52.3-64.6)', '76.03% (62.9-83.2)', '69.44%'],
    ['5-fold LoRA ensemble + TTA', '53.36% (46.7-58.3)', '78.94% (66.1-86.4)', '64.30%'],
    ['Multi-layer SVM', '55.11% (49.1-59.1)', '78.14% (65.0-85.9)', '56.63%'],
    ['v1.1 ensemble, locked threshold', '52.29% (46.1-56.8)', '78.99% (66.0-86.4)', '61.70%'],
    ['Cell size only', '58.71% (49.6-64.7)', '70.02% (56.8-79.6)', '75.15%'],
  ], [3360, 2000, 2000, 2000], 'Locked models on the untouched preliminary test and on previously seen sets'));
  add(P('The cause is visible in Table 21 and Figure 14: the normal cells of the new patients are almost as large as blasts. A model that uses size calls most of them abnormal, and a model that exploits the development data better, as the ensemble does, makes this worse. Validation, with three normal patients, could not reveal it.'));
  add(table(['Median cell area (share of the frame)', 'Normal (hem)', 'ALL'], [
    ['C-NMC train', '11.8%', '17.1%'], ['C-NMC validation', '11.7%', '18.2%'],
    ['C-NMC test', '13.2%', '18.4%'], ['Preliminary test', '16.0%', '17.2%'],
  ], [4560, 2400, 2400], 'Cell size by class: the shortcut breaks on new patients'));
  add(figure(F('cell_area_en.png'), 'Distribution of cell area by class in C-NMC train, C-NMC test and the preliminary test (blue: normal, red: B-ALL)', 5.8));
  add(figure(F('v11_en.png'), 'Protocol v1.1 on the preliminary test (left) and AML (middle), and few-label adaptation to AML (right)'));
  add(H2('6.8 Few-label Adaptation to a New Source'));
  add(P('When a few labelled AML cells are available, a logistic regression on the frozen DINOv2 features of those cells alone reaches 77.58% with 5 cells per class, 88.26% with 20 and 91.95% with 50, measured on a fixed half of AML (Table 22). The features contain the information that separates myeloblasts from lymphocytes; what fails is the transfer without target labels. Re-tuning only the threshold of the source model helps little (68.59% with 50 cells), and anchoring the target model to the source weights (L2-SP) is worse than learning from the target cells alone. AML has no patient identifiers, so support and query cells may come from the same patient and these numbers may be optimistic.'));
  add(table(['AML labelled cells per class', '0', '5', '10', '20', '50'], [
    ['Source model only', '61.52', '-', '-', '-', '-'],
    ['Source model + threshold from target cells', '-', '65.50', '67.33', '67.98', '68.59'],
    ['Target-only prototype', '-', '73.02', '75.30', '75.33', '75.85'],
    ['Target-only logistic regression', '-', '77.58', '83.81', '88.26', '91.95'],
    ['Source + target (L2-SP)', '-', '74.54', '79.60', '83.05', '86.97'],
  ], [3460, 1180, 1180, 1180, 1180, 1180], 'Few-label adaptation on AML, macro-F1 (%), 300 trials, hyper-parameters fixed in advance'));
  add(H2('6.9 DE-ViT on the Classification Task'));
  add(P('As a detector on BCCD validation (trial 0), DE-ViT reaches 28.30%, 39.84%, 42.84% and 44.60% AP50 at 1, 5, 10 and 20 shots. For classification, hem and ALL prototypes were built from the support cells of trials 0-4 at 1, 5, 10 and 20 cells per class, and the same 500 balanced query images per set were scored by DE-ViT, by a cosine prototype and by a linear head on frozen DINOv2 with identical supports. DE-ViT is below the cosine prototype at every budget on both sets (Table 23, Figure 16): at 20 cells per class by 4.5 points on C-NMC test and by 17 points on AML. On AML it predicts most cells as abnormal (specificity 20-22% from 5 shots on). DE-ViT is designed to find objects of a class, not to separate two similar cell types, and its region classifier was trained on natural images.'));
  add(table(['Set and method (5 trials)', '1-shot', '5-shot', '10-shot', '20-shot'], [
    ['C-NMC test: DE-ViT', '43.82 ± 8.12', '46.72 ± 7.66', '54.55 ± 3.40', '54.85 ± 8.74'],
    ['C-NMC test: cosine prototype', '48.81 ± 8.81', '55.44 ± 6.05', '58.30 ± 5.77', '59.39 ± 3.17'],
    ['C-NMC test: linear head', '49.09 ± 9.51', '57.12 ± 5.78', '59.71 ± 5.66', '63.09 ± 6.94'],
    ['AML: DE-ViT', '43.04 ± 15.94', '45.22 ± 4.90', '43.81 ± 6.95', '48.65 ± 5.32'],
    ['AML: cosine prototype', '46.94 ± 11.08', '54.36 ± 15.67', '52.69 ± 13.77', '65.69 ± 3.64'],
    ['AML: linear head', '46.20 ± 10.92', '57.18 ± 12.58', '51.76 ± 12.46', '61.58 ± 5.61'],
  ], W2, 'DE-ViT and DINOv2 baselines on identical supports and 500 balanced queries per set, macro-F1 (%)'));
  add(P('With five trials the standard deviations are large, so differences of a few points between the cosine prototype and the linear head are not meaningful; the gap to DE-ViT at 20 shots on AML is.'));
  add(figure(F('devit_en.png'), 'DE-ViT against a cosine prototype and a linear head on the same supports and queries'));
  add(H2('6.10 Prototype and User Interface'));
  add(P('The prototype is a local web application (scripts/serve_local_demo.py). The user uploads a single-cell or smear image and chooses LoRA, ProtoNet or the cosine baseline. In smear mode YOLO finds up to ten WBC and each crop is classified. For each cell the page shows the label, the probability of abnormality, the confidence, a warning if the cell size lies outside the 1st-99th percentile of training (8.1-24.5% of the frame), and an Integrated-Gradients heatmap (Figure 17). Inference takes 0.3-1.3 s per cell on a laptop GPU.'));
  add(figure(F('heatmaps_en.png'), 'Integrated-Gradients heatmaps returned by the prototype for two C-NMC cells, one BCCD smear crop and one AML cell'));
  add(P('Input x Gradient places 57% of the attribution on the black background, because black is not zero after ImageNet normalisation. Integrated Gradients with a black baseline avoids this: 99.6% of the attribution lies inside the cell on 60 validation images (minimum 99.3%), and no prediction changed.'));
  add(P('Table 24 and Figure 18 summarise calibration. LoRA is well calibrated on the previously seen test (ECE 2.1%) but over-confident on new patients (mean confidence 78.5%, accuracy 69.6%). Temperature scaling fitted on validation made both worse, and fitting on validation plus the old test still did not help on new patients, so raw LoRA and ProtoNet scores are kept and the prototype states the limitation. The cosine baseline, whose raw scores stay near 0.5, is temperature-scaled (validation ECE from 26.2% to 2.3%).'));
  add(table(['LoRA calibration', 'Mean confidence', 'Accuracy', 'ECE', 'Brier'], [
    ['C-NMC validation, raw', '81.8%', '87.5%', '6.0%', '0.099'],
    ['C-NMC test, raw', '81.2%', '81.5%', '2.1%', '0.135'],
    ['C-NMC test, temperature from validation (T = 0.71)', '87.0%', '81.5%', '5.7%', '0.138'],
    ['Preliminary test, raw', '78.5%', '69.6%', '10.5%', '0.216'],
    ['Preliminary test, temperature from validation', '84.5%', '69.6%', '16.4%', '0.233'],
    ['Preliminary test, temperature from validation + test (T = 0.84)', '81.6%', '69.6%', '13.7%', '0.224'],
  ], [4760, 1250, 1150, 1000, 1200], 'Calibration of the prototype\'s LoRA classifier'));
  add(figure(F('reliability_en.png'), 'Reliability diagram of LoRA: stated confidence against observed accuracy', 4.6));

  // =====================================================================
  add(H1('7. Discussion'));
  add(H2('7.1 Answers to the Research Questions'));
  add(N('**Detection with few boxes.** Yes. With 20 annotated images and a long schedule, YOLO11n reaches 96.66% AP50, 1.8 points below full supervision. DE-ViT is useful only below 20 images and produces many false positives. With the short schedule, YOLO varies strongly between support draws and even between runs on the same draw.'));
  add(N('**Labels needed.** With a frozen backbone, macro-F1 on C-NMC test rises from 45.6% with one cell to 62.1% with 20 and 71.4% with 400 per class; LoRA with all 3,455 cells reaches 75%. The domain is hard, and a few cells give a useful but weak classifier.'));
  add(N('**Best adapter.** With few labels the linear head, ProtoNet and LoRA are statistically indistinguishable and all beat the cosine prototype by 2-3 points. With all labels, LoRA is best. DE-ViT is not competitive on classification.'));
  add(N('**Self-supervised adaptation.** No: continued SSL lowered few-shot performance by 1.6 points at 20 shots.'));
  add(N('**Stain normalisation across sources.** Colour handling alone does not transfer: on C-NMC it adds under one point, and on AML the decisive step was isolating the cell from the background, not colour transfer. The recovered AML score is largely explained by cell size: only LoRA without colour processing exceeds the size-only control, by 2.5 points, and every method falls to about 50% when size is removed.'));
  add(H2('7.2 Threats to Validity'));
  add(B('**Test reuse.** C-NMC test and AML were inspected several times during development; results on them after the first look are follow-ups. Only the preliminary test is an unused hold-out, and it was opened once.'));
  add(B('**Few patients.** Validation contains 3 normal and 11 ALL patients, the test 14 and 17, the preliminary test 15 and 12. Patient-level confidence intervals are wide (about ±10 points).'));
  add(B('**Image-level splits.** BCCD and AML lack patient identifiers; detection and AML adaptation results may be optimistic.'));
  add(B('**Seeds and GPU non-determinism.** Three seeds show variation of about 0.1-0.5 points for the head, 0.2-1 point for LoRA on C-NMC test, and up to 6 points (SD) for LoRA on AML. Repeating a run with the same seed does not give the same LoRA or few-shot YOLO model, so single runs of these two methods should not be compared at the level of a few points.'));
  add(B('**Proxy task on AML.** LYT versus MYO differs from B-ALL versus haematogones; the AML results measure robustness of the pipeline, not detection of the same disease.'));
  add(H2('7.3 Clinical and Ethical Considerations'));
  add(P('The prototype is intended for research on screening support. Its specificity on new patients is low, so in practice it would flag many normal cells, and its confidence is over-stated on unfamiliar data. It must not be used for diagnosis. All datasets are public and de-identified; images and weights are kept out of the repository, which publishes only code, configuration and aggregate results. The size shortcut illustrates a general risk of medical AI: a model can look strong on its development hospital and fail silently elsewhere. Reporting such negative results, with controls that expose them, is part of the contribution.'));
  add(H2('7.4 Difficulties and Problems'));
  add(B('**Preprocessing fault.** The stain mask silently assumed a black background. It was found by inspecting an implausible result and fixed with a method chosen on a different dataset.'));
  add(B('**Shortcut learning.** Cell size explains much of the performance and fails on new patients. Without another labelled hold-out a size-invariant model could not be validly selected; the C-NMC final-phase test labels are not public.'));
  add(B('**Data leakage.** One preliminary-test subject shared six exact images with validation and was removed before evaluation.'));
  add(B('**Compute.** Everything had to fit on a Windows laptop GPU with 8 GB, including DE-ViT, which normally requires compiling a C++ extension.'));
  add(B('**Missing end-to-end labels.** No dataset has smears with boxes and a disease label per cell, so malignant-cell detection on whole smears could not be measured.'));

  // =====================================================================
  add(H1('8. Future Work'));
  add(B('Obtain a second labelled source of B-ALL cells with patient identifiers, so that a size-invariant model can be selected and tested honestly.'));
  add(B('Normalise for magnification (micrometres per pixel) instead of discarding size, and report per-patient results.'));
  add(B('Use the few-label adaptation of Section 6.8 as the deployment recipe: label 20-50 cells from each new microscope before use, and measure it with patient-grouped splits.'));
  add(B('Evaluate a blood-specific foundation model after checking that its pre-training data exclude the test sets.'));
  add(B('Annotate smears with per-cell disease labels to evaluate the full detection-plus-classification pipeline, and measure few-shot YOLO over repeated runs as well as support draws.'));
  add(B('Improve calibration on new sources, for example with conformal prediction or with a small labelled calibration set from each site.'));

  // =====================================================================
  add(H1('9. Conclusion'));
  add(P('We built and evaluated a few-shot pipeline for blood-cell screening with YOLO, DINOv2, Prototypical Networks, LoRA and DE-ViT under a locked, paired protocol. YOLO localises white blood cells almost as well with 20 labelled images as with 205. On the single-cell task, learned heads, ProtoNet and LoRA give similar results with few labels, and full-data LoRA reaches 75% macro-F1 on C-NMC test, while self-supervised adaptation and DE-ViT did not help.'));
  add(P('A careful evaluation uncovered a preprocessing fault in the cross-source test and, more importantly, a size shortcut that makes the models fail on new patients, even after tuning that improved every development metric. The most useful practical result is that 20 labelled cells per class from a new source raise macro-F1 on that source to 88%. The prototype returns predictions with measured confidence and heatmaps, and states where it should not be trusted.'));

  // =====================================================================
  add(H1('Appendix A. Reproducing the Results'));
  add(P('All commands run from the repository root on Windows with the project virtual environment (.venv, PyTorch with CUDA). DE-ViT uses a separate environment (.venv-devit) with the pinned upstream code in vendor/devit.'));
  add(table(['Step', 'Command'], [
    ['Data', 'python scripts/download_data.py; python scripts/prepare_data.py'],
    ['Cross-source evaluation', 'python scripts/run_local_crosssource.py --config configs/local_crosssource_full.json --stage all'],
    ['Protocol v1.1', 'python scripts/run_v11.py --stage all'],
    ['DE-ViT', 'python scripts/run_devit_classification.py --bccd; python scripts/run_devit_classification.py --full'],
    ['Detection trials', 'python scripts/run_detection_trials.py'],
    ['Demo calibration', 'python scripts/calibrate_demo.py'],
    ['Prototype', 'python scripts/serve_local_demo.py (then open http://127.0.0.1:7860)'],
    ['Tests', 'python -m unittest discover -s tests'],
    ['This report', 'python report/figures_en.py; python report/figures_extra.py; node report/build_report.js'],
  ], [2200, 7160], 'Commands that reproduce each part of the report'));
  add(P('The repository is organised as follows.'));
  add(table(['Folder', 'Contents'], [
    ['bloodcells/', 'Data loaders, adapters (LoRA, projection), stain transfer, cell isolation, SSL losses, prototype engine'],
    ['scripts/', 'Data preparation, training and evaluation runners, report generators, local demo server'],
    ['configs/', 'Locked protocol and experiment configurations'],
    ['tests/', 'Unit and artifact tests (patient leakage, budgets, cache parity, segmentation, folds)'],
    ['docs/, output/', 'Method and status documents; published JSON results and figures'],
    ['report/', 'This report, its figures and the scripts that build them'],
  ], [2000, 7360], 'Repository structure'));

  // =====================================================================
  add(H1('References'));
  [
    '[1] A. Gupta and R. Gupta, "ALL Challenge dataset of ISBI 2019 (C-NMC 2019)," The Cancer Imaging Archive, 2019, doi:10.7937/tcia.2019.dc64i46r.',
    '[2] C. Matek, S. Schwarz, C. Marr and K. Spiekermann, "A single-cell morphological dataset of leukocytes from AML patients and non-malignant controls (AML-Cytomorphology_LMU)," The Cancer Imaging Archive, 2019, doi:10.7937/tcia.2019.36f5o9ld.',
    '[3] Shenggan, "BCCD Dataset," GitHub repository, https://github.com/Shenggan/BCCD_Dataset.',
    '[4] G. Jocher, J. Qiu and A. Chaurasia, "Ultralytics YOLO," https://github.com/ultralytics/ultralytics.',
    '[5] M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," Transactions on Machine Learning Research, 2024.',
    '[6] J. Snell, K. Swersky and R. Zemel, "Prototypical Networks for Few-shot Learning," NeurIPS, 2017.',
    '[7] E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR, 2022.',
    '[8] X. Zhang, Y. Wang and A. Boularias, "Detect Everything with Few Examples," arXiv:2309.12969, 2023.',
    '[9] E. Reinhard, M. Ashikhmin, B. Gooch and P. Shirley, "Color Transfer between Images," IEEE Computer Graphics and Applications, 2001.',
    '[10] M. Sundararajan, A. Taly and Q. Yan, "Axiomatic Attribution for Deep Networks," ICML, 2017.',
    '[11] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks," ICML, 2017.',
  ].forEach(r => add(new Paragraph({ children: [new TextRun(r)], spacing: { after: 100 }, indent: { left: 440, hanging: 440 } })));
  return body;
};
