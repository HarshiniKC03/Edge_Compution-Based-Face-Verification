import sqlite3
import pandas as pd

# ================= DATABASE =================

conn = sqlite3.connect("voters.db")

cursor = conn.cursor()

# ================= READ EXCEL =================

df = pd.read_excel("voter_list.xlsx")

# ================= INSERT VOTERS =================

for _, row in df.iterrows():

    cursor.execute("""
INSERT OR IGNORE INTO voters
(
    name,
    email,
    phone,
    voter_id,
    registered
)

VALUES (?, ?, ?, ?, ?)
""", (

    row["name"],
    None,
    None,
    row["voter_id"],
    0

))
conn.commit()

conn.close()

print("✅ Government voters imported successfully")