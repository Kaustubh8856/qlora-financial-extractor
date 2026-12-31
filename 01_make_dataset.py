"""Make 900 training, 100 validation and 60 test examples in data/."""
import random
import sys

from dataset import NEW_STYLES, TEST_COMPANIES, TRAIN_COMPANIES, TRAIN_STYLES, answer_text, make, save
from settings import SEED

sys.stdout.reconfigure(encoding="utf-8")
rng = random.Random(SEED)
practice = make(rng, 1000, TRAIN_COMPANIES, TRAIN_STYLES)
# Half of the test set is in styles the model never saw. That shows if it learned the task or only our sentences.
test = make(rng, 30, TEST_COMPANIES, TRAIN_STYLES) + make(rng, 30, TEST_COMPANIES, NEW_STYLES)

save("train", practice[:900])
save("validation", practice[900:])
save("test", test)

for row in practice[:3]:
    print(f"--- {row['style']}\n{row['text']}\n\n{answer_text(row)}\n")
print("Saved 900 training, 100 validation and 60 test examples in data/")
