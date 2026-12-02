import sys
import time

sys.path.insert(0, "/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/templates")
import _inject_stress_strain as m

t0 = time.time()
print(m.process_run("/mnt/c/code/2-cae/physicsnemo/examples/structural_mechanics/openradioss_dataset_gen/bumper_beam/dataset/run1/"))
print("took", time.time() - t0, "s")
