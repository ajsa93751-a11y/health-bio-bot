---
name: CREMA-D emotion training
description: Non-obvious TFDS and training constraints for the local CNN-LSTM emotion model.
---

CREMA-D's TFDS ClassLabel names are abbreviated (`ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`) and must be mapped before indexing the model's canonical six-label order.

**Why:** Treating the abbreviations as full emotion names stops the generator during the first training pass.

**How to apply:** Keep the label alias mapping close to the model preprocessing, and use `.repeat()` plus explicit `steps_per_epoch` and `validation_steps` for `tf.data.Dataset.from_generator` pipelines so later epochs do not receive an exhausted iterator.