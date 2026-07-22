import sqlite3

conn = sqlite3.connect("voters.db")
cursor = conn.cursor()

cursor.execute("SELECT * FROM voters")

rows = cursor.fetchall()

for row in rows:
    print(row)

conn.close()