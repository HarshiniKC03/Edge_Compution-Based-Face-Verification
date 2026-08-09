// ======================================
// LOGOUT
// ======================================

const logoutBtn = document.getElementById("logoutBtn");

logoutBtn.addEventListener("click", function () {

    const confirmLogout = confirm("Are you sure you want to logout?");

    if (confirmLogout) {

        window.location.href = "admin.html";

    }

});

// ======================================
// DUMMY DATA
// (Later Flask Database replace madona)
// ======================================

let pendingCandidates = [

    {
        id: "C001",
        name: "Rahul",
        party: "ABC Party",
        constituency: "Bangalore"
    },

    {
        id: "C002",
        name: "Priya",
        party: "XYZ Party",
        constituency: "Mysore"
    }

];

let registeredUsers = [

    {
        id: "V001",
        name: "Ravi",
        type: "Voter",
        phone: "9876543210",
        status: "Registered"
    },

    {
        id: "V002",
        name: "Meena",
        type: "Voter",
        phone: "9988776655",
        status: "Registered"
    }

];

// ======================================
// TABLE REFERENCES
// ======================================

const candidateTable =
document.getElementById("candidateTable");

const userTable =
document.getElementById("userTable");

const registeredCount =
document.getElementById("registeredCount");

const pendingCount =
document.getElementById("pendingCount");

// ======================================
// LOAD DASHBOARD
// ======================================

loadDashboard();

function loadDashboard(){

    loadPendingCandidates();

    loadRegisteredUsers();

    updateCounts();

}

// ======================================
// COUNTS
// ======================================

function updateCounts(){

    registeredCount.innerHTML =
    registeredUsers.length;

    pendingCount.innerHTML =
    pendingCandidates.length;

}

// ======================================
// PENDING CANDIDATES
// ======================================

function loadPendingCandidates(){

    candidateTable.innerHTML = "";

    pendingCandidates.forEach((candidate,index)=>{

        candidateTable.innerHTML += `

        <tr>

            <td>${candidate.id}</td>

            <td>${candidate.name}</td>

            <td>${candidate.party}</td>

            <td>${candidate.constituency}</td>

            <td>

                <button
                    class="approve-btn"
                    onclick="approveCandidate(${index})">

                    Approve

                </button>

            </td>

        </tr>

        `;

    });

}

// ======================================
// REGISTERED USERS
// ======================================

function loadRegisteredUsers(){

    userTable.innerHTML = "";

    registeredUsers.forEach(user=>{

        userTable.innerHTML += `

        <tr>

            <td>${user.id}</td>

            <td>${user.name}</td>

            <td>${user.type}</td>

            <td>${user.phone}</td>

            <td>

                <span class="status approved">

                    ${user.status}

                </span>

            </td>

        </tr>

        `;

    });

}

// ======================================
// APPROVE CANDIDATE
// ======================================

function approveCandidate(index){

    const candidate = pendingCandidates[index];

    registeredUsers.push({

        id: candidate.id,

        name: candidate.name,

        type: "Candidate",

        phone: "-",

        status: "Approved"

    });

    pendingCandidates.splice(index,1);

    loadDashboard();

    alert(candidate.name + " Approved Successfully!");

}