// ======================================
// REGISTRATION TYPE
// ======================================

const params = new URLSearchParams(window.location.search);
const type = params.get("type");

const title = document.getElementById("formTitle");
const idLabel = document.getElementById("idLabel");
const candidateFields = document.getElementById("candidateFields");
const faceSection = document.getElementById("faceSection");
const userId = document.getElementById("userId");
let typingTimer;

userId.addEventListener("input", () => {

    clearTimeout(typingTimer);

    typingTimer = setTimeout(fetchVoterName, 100);

});

if(type === "candidate"){

    title.innerHTML = "Candidate Registration";
    idLabel.innerHTML = "Voter ID";
    candidateFields.style.display = "block";

    faceSection.style.display = "none";

}else{

    title.innerHTML = "Voter Registration";
    idLabel.innerHTML = "Voter ID";
    candidateFields.style.display = "none";

    faceSection.style.display = "flex";

}

// ======================================
// CAMERA
// ======================================

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

async function startCamera(){

    try{

        const stream = await navigator.mediaDevices.getUserMedia({

            video:{
                width:640,
                height:480,
                facingMode:"user"
            },

            audio:false

        });

        video.srcObject = stream;

    }

    catch(err){

        alert("Camera access denied.");

        console.log(err);

    }

}



// ======================================
// AUTO CAPTURE
// ======================================

const captureBtn = document.getElementById("captureBtn");

const registerBtn = document.getElementById("registerBtn");
const party = document.getElementById("party");

if(party){

    party.addEventListener("input", checkCandidateForm);

}

const previewImages = [

document.getElementById("img1"),
document.getElementById("img2"),
document.getElementById("img3"),
document.getElementById("img4"),
document.getElementById("img5")

];

let capturedImages = [];

let captureIndex = 0;

captureBtn.addEventListener("click",startCapture);

async function startCapture(){

    const name = document.getElementById("name").value.trim();
    const userId = document.getElementById("userId").value.trim();
    const email = document.getElementById("email").value.trim();
    const phone = document.getElementById("phone").value.trim();

    if(name.length < 3 || /\d/.test(name)){
        alert("Please enter a valid Full Name.");
        return;
    }

    if(userId === ""){
        alert("Please enter your ID.");
        return;
    }

    const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if(!emailPattern.test(email)){
        alert("Please enter a valid Email.");
        return;
    }

    if(!/^\d{10}$/.test(phone)){
        alert("Please enter a valid 10-digit Phone Number.");
        return;
    }

    if(type === "candidate"){
        const party = document.getElementById("party").value.trim();
       

        if(party === ""){
            alert("Please enter Party Name.");
            return;
        }

    }

    alert(`Camera Guidelines

• Face should be clearly visible
• Remove mask/cap
• Ensure good lighting
• Look straight at the camera

Click OK to start capturing 5 face images.`);
    await startCamera();
    await new Promise(resolve => setTimeout(resolve, 1000));
    captureBtn.disabled = true;
    captureBtn.innerHTML = "Capturing...";
    captureBtn.style.opacity = "0.6";
    captureBtn.style.cursor = "not-allowed";
    capturedImages = [];
    captureIndex = 0;
   
    autoCapture();
}

function autoCapture(){

    if(captureIndex >= 5){

    captureBtn.innerHTML = "Capture Complete ✓";

    registerBtn.disabled = false;

    // Stop Camera
    const stream = video.srcObject;

    if(stream){
        stream.getTracks().forEach(track => track.stop());
    }

    video.srcObject = null;

    return;
}

    ctx.drawImage(

        video,

        0,

        0,

        canvas.width,

        canvas.height

    );

    const imageData=canvas.toDataURL("image/jpeg");

    capturedImages.push(imageData);

    previewImages[captureIndex].src=imageData;

    previewImages[captureIndex].style.display="block";

    captureIndex++;

    setTimeout(autoCapture,1000);

}

// ======================================
// REGISTER
// ======================================

registerBtn.addEventListener("click", async () => {
    registerBtn.disabled = true;
    registerBtn.innerHTML = "Registering...";
    if(type === "voter" && capturedImages.length !== 5){
    registerBtn.disabled = false;
    registerBtn.innerHTML = "Register";

    return;
}

    let data = {

        name: document.getElementById("name").value,

        email: document.getElementById("email").value,

        phone: document.getElementById("phone").value,

        voter_id: document.getElementById("userId").value,

        images: capturedImages

    };

    let url = "http://127.0.0.1:5001/register";

    if(type==="candidate"){

        data.party=document.getElementById("party").value;

        url="http://127.0.0.1:5001/register_candidate";

    }

    try{

        const response=await fetch(url,{

            method:"POST",

            headers:{
                "Content-Type":"application/json"
            },

            body:JSON.stringify(data)

        });

        const result=await response.json();
        const registerStatus = document.getElementById("registerStatus");
        if(result.success){
            registerStatus.innerHTML = "✅ Registration Successful";
            registerStatus.style.color = "#16a34a";
            setTimeout(() => { 
                window.location.href = "register.html";
            }, 2000);
        }else{
            const registerStatus = document.getElementById("registerStatus");
            registerStatus.innerHTML = "❌ " + result.msg;
            registerStatus.style.color = "#dc2626";
            const stream = video.srcObject;
            if(stream){
                stream.getTracks().forEach(track => track.stop());
            }
            video.srcObject = null;
            // Enable recapture
            if(type === "voter"){

    captureBtn.disabled = false;
    captureBtn.innerHTML = "Recapture Face";
    captureBtn.style.opacity = "1";
    captureBtn.style.cursor = "pointer";

}
            // Enable register again
            registerBtn.disabled = false;
            registerBtn.innerHTML = "Register";
            // Clear previous images
            capturedImages = [];
            captureIndex = 0;
            previewImages.forEach(img => {
                 img.src = "";
                  img.style.display = "none";
                 });
        }

    }

    catch(err){

        console.log(err);

        alert("Unable to connect to Registration Server");
        registerBtn.disabled = false;
        registerBtn.innerHTML = "Register";

    }

});

async function fetchVoterName() {


    const voterId = userId.value.trim();

    const status = document.getElementById("voterStatus");

    if(voterId === ""){

        status.innerHTML = "";
        document.getElementById("name").value = "";
        document.getElementById("name").readOnly = false;
        return;

    }

    try{

        const response = await fetch(
        `http://127.0.0.1:5001/get_voter/${voterId}?type=${type}`
       );

        const result = await response.json();

        if(result.success){

            if(type.toLowerCase() === "voter"){
                status.innerHTML = "✅ Valid Voter ID";
                status.style.color = "#22c55e";
                document.getElementById("name").value = result.name;
                document.getElementById("name").readOnly = true;
            }
            else if(type.toLowerCase() === "candidate"){
                if(result.registered != 1){
                    status.innerHTML = "❌ Complete Voter Registration First";
                    status.style.color = "#ef4444";
                    return;
                }
                status.innerHTML = "✅ Registered Voter";
                status.style.color = "#22c55e";
                document.getElementById("name").value = result.name;
                document.getElementById("email").value = result.email;
                document.getElementById("phone").value = result.phone;
                document.getElementById("name").readOnly = true;
                document.getElementById("email").readOnly = true;
                document.getElementById("phone").readOnly = true;
                checkCandidateForm();
            }
        }
        else{
            status.innerHTML = "❌ " + result.msg;
            status.style.color = "#ef4444";
            document.getElementById("name").value = "";
            document.getElementById("email").value = "";
            document.getElementById("phone").value = "";
            document.getElementById("name").readOnly = false;
            document.getElementById("email").readOnly = false;
            document.getElementById("phone").readOnly = false;
            registerBtn.disabled = true;
        }

    }catch(error){

        status.innerHTML = "⚠ Unable to connect to server";
        status.style.color = "#f59e0b";

        console.log(error);

    }

}

function checkCandidateForm() {

    if(type !== "candidate") return;

    const voterId = document.getElementById("userId").value.trim();
    const name = document.getElementById("name").value.trim();
    const email = document.getElementById("email").value.trim();
    const phone = document.getElementById("phone").value.trim();
    const party = document.getElementById("party").value.trim();

    if(
        voterId !== "" &&
        name !== "" &&
        email !== "" &&
        phone !== "" &&
        party !== ""
    ){
        registerBtn.disabled = false;
    }else{
        registerBtn.disabled = true;
    }
}