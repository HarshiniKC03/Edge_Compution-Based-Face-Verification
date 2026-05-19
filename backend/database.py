import sqlite3

DB_NAME = "voters.db"


# ================= CONNECT DATABASE =================
def connect_db():

    return sqlite3.connect(DB_NAME)


# ================= CREATE TABLES =================
def create_table():

    conn = connect_db()

    cursor = conn.cursor()

    # ================= VOTERS TABLE =================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS voters (

        name TEXT,

        email TEXT,

        phone TEXT,

        voter_id TEXT PRIMARY KEY,

        template BLOB,
                   
        user_salt TEXT,

        has_voted INTEGER DEFAULT 0,

        status TEXT DEFAULT 'pending'
    )
    """)

    # ================= CANDIDATES TABLE =================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidates (

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        name TEXT,

        email TEXT,

        phone TEXT,

        voter_id TEXT UNIQUE,

        party TEXT,

        template BLOB,
                   
        user_salt TEXT,

        status TEXT DEFAULT 'pending'
    )
    """)

    conn.commit()

    conn.close()

    print("✅ Database tables created")


# ================= INSERT VOTER =================
def insert_user(voter_id, name, email, phone, encoding, user_salt):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    INSERT OR REPLACE INTO voters
    (voter_id, name, email, phone, template, user_salt)

    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        voter_id,
        name,
        email,
        phone,
        encoding,
        user_salt
    ))

    conn.commit()

    conn.close()

    print(f"✅ User saved: {name}")


# ================= GET ALL VOTERS =================
def get_all_users():

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT voter_id, name, template, user_salt
    FROM voters
    """)

    users = cursor.fetchall()

    conn.close()

    return users

def get_user_salt(voter_id):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT user_salt
    FROM voters
    WHERE voter_id = ?
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0]

    return None
# ================= UPDATE VOTER STATUS =================
def update_user_status(voter_id, status):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    UPDATE voters
    SET status = ?
    WHERE voter_id = ?
    """, (
        status,
        voter_id
    ))

    conn.commit()

    conn.close()

    print(f"✅ Voter status updated: {voter_id} → {status}")


# ================= GET VOTER STATUS =================
def get_user_status(voter_id):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT status
    FROM voters
    WHERE voter_id = ?
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0]

    return None


# ================= MARK VOTED =================
def mark_voted(voter_id):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    UPDATE voters
    SET has_voted = 1
    WHERE voter_id = ?
    """, (voter_id,))

    conn.commit()

    conn.close()

    print(f"✅ Vote marked for {voter_id}")


# ================= CHECK VOTED =================
def has_user_voted(voter_id):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT has_voted
    FROM voters
    WHERE voter_id = ?
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0] == 1

    return False


# ================= INSERT CANDIDATE =================
def insert_candidate(
    voter_id,
    name,
    email,
    phone,
    party,
    encoding,
    user_salt
):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    INSERT OR REPLACE INTO candidates
    (
        voter_id,
        name,
        email,
        phone,
        party,
        template,
        user_salt,
        status
    )

    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        voter_id,
        name,
        email,
        phone,
        party,
        encoding,
        user_salt,
        "pending"
    ))

    conn.commit()

    conn.close()

    print(f"✅ Candidate saved: {name}")


# ================= GET ACCEPTED CANDIDATES =================
def get_candidates():

    conn = connect_db()

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
    SELECT
        name,
        party
    FROM candidates
    WHERE status='accepted'
    """)

    rows = cursor.fetchall()

    conn.close()

    candidates = []

    for row in rows:

        candidates.append({

            "name": row["name"],

            "party": row["party"],

            "symbol": "🗳️"
        })

    return candidates


# ================= UPDATE CANDIDATE STATUS =================
def update_candidate_status(voter_id, status):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    UPDATE candidates
    SET status = ?
    WHERE voter_id = ?
    """, (
        status,
        voter_id
    ))

    conn.commit()

    conn.close()

    print(f"✅ Candidate status updated: {voter_id} → {status}")


# ================= GET CANDIDATE STATUS =================
def get_candidate_status(voter_id):

    conn = connect_db()

    cursor = conn.cursor()

    cursor.execute("""
    SELECT status
    FROM candidates
    WHERE voter_id = ?
    """, (voter_id,))

    row = cursor.fetchone()

    conn.close()

    if row:
        return row[0]

    return None


# ================= MAIN =================
if __name__ == "__main__":

    create_table()

    print("✅ Database setup complete")