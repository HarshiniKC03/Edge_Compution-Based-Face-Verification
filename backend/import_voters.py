import sqlite3
import pandas as pd

DB_NAME = "voters.db"

# ================= DATABASE =================

conn = sqlite3.connect(DB_NAME)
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
        str(row["voter_id"]).strip(),
        0
    ))

conn.commit()
conn.close()

print("✅ Government voters imported successfully")