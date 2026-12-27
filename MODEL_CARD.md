# Model card: vgg16-ocsvm, legacy-1.0

## Intended use
Educational ML engineering / anomaly triage. Analyze the statistical distance of still images from a learned image embedding distribution. Not a deepfake probability, face verification, identity recognition or forensic certification.

## Architecture and artifacts
- VGG16 pretrained ImageNet feature extractor, global average pooling (512 dimensions); 224x224 RGB input and VGG16 preprocessing.
- StandardScaler + RBF One-Class SVM. Existing SVM has nu=0.3. Score < 0 signals a distributional outlier at the default threshold.
- Artifacts serialized with sklearn 1.7.2; verified SHA-256 identifiers in model_manifest.json. Never load untrusted joblib/pickle artifacts.
- Exact legacy training set, split, date, and preprocessing provenance were not retained. Historical repository script used CelebA. The current shared pipeline uses EXIF correction and consistent RGB resizing; any shift needs empirical benchmark assessment.

## Evaluation
Synthetic fixtures in CI prove executable inference, not model discrimination. No real benchmark results, subgroup fairness results, or calibrated probabilities are claimed. A legitimate evaluation should document data rights, generation methods, compression shifts, identity/scene separation, sample sizes and confidence intervals. Examine false negatives/positives across demographic groups, camera conditions and generators.

## Failure modes and risks
Benign distribution shifts can score anomalous; sophisticated manipulated images may score normal. Resizing can destroy forensic details. Anomaly scoring is not grounded evidence of manipulation. Model may reflect training representation biases. Use manual forensic review and corroborating provenance rather than automatic consequential decisions.

## Governance
Record model versions, checksums, dataset version/provenance, threshold selection, benchmark reports, known failures, monitoring and rollback plan. Require explicit review before replacing artifacts or deploying in a consequential environment. Uploaded images are processed in memory by this app; deployment infrastructure must enforce privacy and retention safeguards separately.
