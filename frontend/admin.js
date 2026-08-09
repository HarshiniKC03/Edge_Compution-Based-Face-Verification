// ======================================
// ADMIN CONFIG
// ======================================

const ADMIN_USERNAME = "admin";
const ADMIN_PASSWORD = "admin123";

// ======================================
// ELEMENTS
// ======================================

const loginPage = document.getElementById("loginPage");
const adminPage = document.getElementById("adminPage");

const loginForm = document.getElementById("adminLoginForm");
const loginBtn = document.querySelector(".login-btn");

const username = document.getElementById("username");
const password = document.getElementById("password");

const loginError = document.getElementById("loginError");

const toast = document.getElementById("toast");

// ======================================
// SHOW PASSWORD
// ======================================

document
.getElementById("togglePassword")
.addEventListener("click",()=>{

    if(password.type==="password"){

        password.type="text";

        document.getElementById("togglePassword").innerHTML=
        `<i class="fa-solid fa-eye-slash"></i> Hide`;

    }

    else{

        password.type="password";

        document.getElementById("togglePassword").innerHTML=
        `<i class="fa-solid fa-eye"></i> Show`;

    }

});

// ======================================
// REMEMBER ME
// ======================================



// ======================================
// LOGIN
// ======================================

loginForm.addEventListener("submit",(e)=>{

    e.preventDefault();

    loginError.innerHTML="";

    loginBtn.disabled=true;

    loginBtn.innerHTML=
    `<i class="fa-solid fa-spinner fa-spin"></i>
     Logging in...`;

    setTimeout(()=>{

        if(

            username.value===ADMIN_USERNAME &&

            password.value===ADMIN_PASSWORD

        ){

            if(document.getElementById("remember").checked){

                localStorage.setItem(

                    "rememberAdmin",
                    true

                );

                localStorage.setItem(

                    "adminUser",

                    username.value

                );

            }

            else{

                localStorage.removeItem("rememberAdmin");

                localStorage.removeItem("adminUser");

            }

            loginPage.style.display="none";

            adminPage.style.display="block";
            sessionStorage.setItem("adminLoggedIn","true");

            showToast(

                "Login Successful",

                "success"

            );

            loadDashboard();

        }

        else{

            loginError.innerHTML=

            "Invalid Username or Password";

            loginBtn.disabled=false;

            loginBtn.innerHTML=

            `<i class="fa-solid fa-right-to-bracket"></i>
             Login`;

        }

    },1000);

});

// ======================================
// LOGOUT
// ======================================

document.getElementById("logoutBtn").addEventListener("click", () => {

    if (confirm("Logout from Admin Portal?")) {

        // Clear session
        sessionStorage.removeItem("adminLoggedIn");

        // Redirect to home page
        window.location.href = "index.html";
    }

});

// ======================================
// DASHBOARD MENU
// ======================================
function showSection(section, btn){

    document.querySelectorAll(".page").forEach(page=>{
        page.style.display="none";
    });

    document.querySelectorAll(".menu-btn").forEach(button=>{
        button.classList.remove("active");
    });

    if(section==="dashboard"){
    document.getElementById("dashboardSection").style.display="block";
    loadDashboard();
}
    if(section==="allVoters"){
    document.getElementById("allVotersSection").style.display="block";
    loadVoters();
}
    if(section==="registeredVoters"){
    document.getElementById("registeredVotersSection").style.display="block";
    loadVoters();
}

    if(section==="notRegisteredVoters"){
    document.getElementById("notRegisteredSection").style.display="block";
    loadVoters();
}
if(section==="allCandidates"){
    document.getElementById("allCandidateSection").style.display="block";
    loadCandidates();
}

    if(section==="candidates"){
    document.getElementById("candidateSection").style.display="block";
    loadCandidates();
}

    if(section==="approved"){
    document.getElementById("approvedSection").style.display="block";
    loadCandidates();
}

if(section==="rejected"){
    document.getElementById("rejectedSection").style.display="block";
    loadCandidates();
}

    btn.classList.add("active");

}

// ======================================
// TOAST
// ======================================

function showToast(message,type){

    toast.innerHTML=message;

    toast.className="show";

    if(type==="error")

        toast.classList.add("error");

    if(type==="warning")

        toast.classList.add("warning");

    setTimeout(()=>{

        toast.className="";

    },3000);

}

// ======================================
// DASHBOARD
// ======================================

// ======================================
// LOAD VOTERS
// ======================================

async function loadVoters(){
    let notRegistered = 0;
    try{

        const response = await fetch(
            "http://127.0.0.1:5001/get_voters"
        );

        const voters = await response.json();

       const allBody =
document.getElementById("voterTableBody");

const registeredBody =
document.getElementById("registeredVoterBody");

const notRegisteredBody =
document.getElementById("notRegisteredBody");
let allHTML = "";
let registeredHTML = "";
let notRegisteredHTML = "";
allBody.innerHTML = "";
registeredBody.innerHTML = "";
notRegisteredBody.innerHTML = "";

        let registered = 0;
        console.log("Total voters:", voters.length);
        voters.forEach(voter=>{

    // ALL VOTERS

    allHTML += `
    <tr>
        <td>${voter.voter_id}</td>
        <td>${voter.name}</td>
        <td>${voter.email ?? "-"}</td>
        <td>${voter.phone ?? "-"}</td>
        <td>
            <span class="status ${voter.registered==1?"approved":"pending"}">
                ${voter.registered==1?"Registered":"Not Registered"}
            </span>
        </td>
    </tr>
    `;

    if(voter.registered==1){

        registered++;

        registeredHTML += `
        <tr>
            <td>${voter.voter_id}</td>
            <td>${voter.name}</td>
            <td>${voter.email ?? "-"}</td>
            <td>${voter.phone ?? "-"}</td>
        </tr>
        `;

    }

    else{

        notRegisteredHTML += `
        <tr>
            <td>${voter.voter_id}</td>
            <td>${voter.name}</td>
            <td>${voter.email ?? "-"}</td>
            <td>${voter.phone ?? "-"}</td>
        </tr>
        `;
        notRegistered++;

    }

});
allBody.innerHTML = allHTML;
registeredBody.innerHTML = registeredHTML;
notRegisteredBody.innerHTML = notRegisteredHTML;
        document.getElementById("totalVoters").innerHTML =
voters.length;

document.getElementById("registeredVoters").innerHTML =
registered;



    }

    catch(error){

        console.log(error);

        showToast(
            "Unable to load voters",
            "error"
        );

    }

}

// ======================================
// LOAD CANDIDATES
// ======================================
async function loadCandidates(){

    try{

        const response = await fetch(
            "http://127.0.0.1:5001/get_candidates"
        );

        const candidates = await response.json();

        const allBody =
document.getElementById("allCandidateTableBody");
        const pendingBody =
document.getElementById("candidateTableBody");
        const approvedBody =
        document.getElementById("approvedCandidateBody");

        const rejectedBody =
        document.getElementById("rejectedCandidateBody");

        allBody.innerHTML = "";
pendingBody.innerHTML = "";
approvedBody.innerHTML = "";
rejectedBody.innerHTML = "";
        let pending = 0;
        let approved = 0;
       let allHTML = "";
let pendingHTML = "";
let approvedHTML = "";
let rejectedHTML = "";
        candidates.forEach(candidate=>{
         allHTML += `
<tr>
    <td>${candidate.voter_id}</td>
    <td>${candidate.name}</td>
    <td>${candidate.email}</td>
    <td>${candidate.phone}</td>
    <td>${candidate.party}</td>
    <td>
        <span class="status ${candidate.status}">
            ${candidate.status}
        </span>
    </td>
</tr>
`;
            if(candidate.status=="pending"){

                pending++;

                pendingHTML += `

                <tr>

                    <td>${candidate.voter_id}</td>

                    <td>${candidate.name}</td>

                    <td>${candidate.email}</td>

                    <td>${candidate.phone}</td>

                    <td>${candidate.party}</td>

                    <td>
                        <span class="status pending">
                        Pending
                        </span>
                    </td>

                    <td>

                        <div class="action-buttons">

                            <button
                            class="accept-btn"
                            onclick="approveCandidate('${candidate.voter_id}')">

                            Accept

                            </button>

                            <button
                            class="reject-btn"
                            onclick="rejectCandidate('${candidate.voter_id}')">

                            Reject

                            </button>

                        </div>

                    </td>

                </tr>

                `;

            }

            else if(candidate.status=="approved"){

                approved++;

                approvedHTML += `

                <tr>

                    <td>${candidate.voter_id}</td>

                    <td>${candidate.name}</td>

                    <td>${candidate.email}</td>

                    <td>${candidate.phone}</td>

                    <td>${candidate.party}</td>

                    <td>

                        <span class="status approved">

                        Approved

                        </span>

                    </td>

                </tr>

                `;

            }

            else{

                rejectedHTML += `

                <tr>

                    <td>${candidate.voter_id}</td>

                    <td>${candidate.name}</td>

                    <td>${candidate.email}</td>

                    <td>${candidate.phone}</td>

                    <td>${candidate.party}</td>

                    <td>

                        <span class="status rejected">

                        Rejected

                        </span>

                    </td>

                </tr>

                `;

            }

        });
allBody.innerHTML = allHTML;
pendingBody.innerHTML = pendingHTML;
approvedBody.innerHTML = approvedHTML;
rejectedBody.innerHTML = rejectedHTML;
        document.getElementById("totalCandidates").innerHTML =
        candidates.length;

        document.getElementById("pendingCandidates").innerHTML =
        pending;

    }

    catch(error){

        console.log(error);

        showToast(
            "Unable to load candidates",
            "error"
        );

    }

}
// ======================================
// APPROVE CANDIDATE
// ======================================
async function approveCandidate(voterId){

    if(!confirm("Approve this candidate?"))
        return;

    const response = await fetch(

        "http://127.0.0.1:5001/update_candidate_status",

        {

            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify({

                voter_id:voterId,

                status:"approved"

            })

        }

    );

    const result = await response.json();

    if(result.success){

        showToast("Candidate Approved","success");

        loadCandidates();
        loadVoters();

    }

}
// ======================================
// REJECT CANDIDATE
// ======================================
async function rejectCandidate(voterId){

    if(!confirm("Reject this candidate?"))
        return;

    const response = await fetch(

        "http://127.0.0.1:5001/update_candidate_status",

        {

            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify({

                voter_id:voterId,

                status:"rejected"

            })

        }

    );

    const result = await response.json();

    if(result.success){

        showToast("Candidate Rejected","warning");

        loadCandidates();
        loadVoters();

    }

}


// ======================================
// AUTO REFRESH
// ======================================

setInterval(()=>{

    if(adminPage.style.display==="block"){

        loadDashboard();

    }

},5000);


// ======================================
// REFRESH BUTTON (OPTIONAL)
// ======================================

function refreshDashboard(){

    loadDashboard();

    showToast(
        "Dashboard Updated",
        "success"
    );

}

async function loadDashboard(){

    try{

        const response = await fetch(
            "http://127.0.0.1:5001/dashboard_stats"
        );

        const data = await response.json();

        document.getElementById("totalVoters").innerHTML =
        data.total_voters;

        document.getElementById("registeredVoters").innerHTML =
        data.registered_voters;

        document.getElementById("totalCandidates").innerHTML =
        data.total_candidates;

        document.getElementById("pendingCandidates").innerHTML =
        data.pending_candidates;

       
    }
    catch(err){

        console.log(err);

    }

}
function enableSearch(inputId, tableId){

    const input = document.getElementById(inputId);

    if(!input) return;

    input.addEventListener("keyup",function(){

        const value = this.value.toLowerCase();

        document.querySelectorAll(`#${tableId} tr`).forEach(row=>{

            row.style.display =
                row.innerText.toLowerCase().includes(value)
                ? ""
                : "none";

        });

    });

}

// ======================================
// INITIAL STATE
// ======================================
window.onload = () => {

    if(localStorage.getItem("rememberAdmin")){
        username.value = localStorage.getItem("adminUser");
        document.getElementById("remember").checked = true;
    }

    if(sessionStorage.getItem("adminLoggedIn") === "true"){
        loginPage.style.display = "none";
        adminPage.style.display = "block";
        loadDashboard();
    }else{
        loginPage.style.display = "block";
        adminPage.style.display = "none";
    }

    // Enable all searches
    enableSearch("allVoterSearch","voterTableBody");
    enableSearch("registeredSearch","registeredVoterBody");
    enableSearch("notRegisteredSearch","notRegisteredBody");
    enableSearch("allCandidateSearch","allCandidateTableBody");
enableSearch("pendingCandidateSearch","candidateTableBody");
    enableSearch("approvedSearch","approvedCandidateBody");
    enableSearch("rejectedSearch","rejectedCandidateBody");
};