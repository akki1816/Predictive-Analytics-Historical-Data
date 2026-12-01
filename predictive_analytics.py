
with open("predictive_analytics.py", "w") as f:
    f.write("# Predictive Analytics Using Historical Data\n")
    f.write("# Python Machine Learning Project\n")
    f.write("import pandas as pd\n")
    f.write("import numpy as np\n")
    f.write("import matplotlib.pyplot as plt\n")
    f.write("from sklearn.linear_model import LinearRegression\n")

print("Python file created successfully!")

from google.colab import files
files.download("predictive_analytics.py")
