const learnBtn = document.getElementById("learnBtn");
const popup = document.getElementById("learnPopup");
const closePopup = document.getElementById("closePopup");
const popupCloseBtn = document.getElementById("popupCloseBtn");

learnBtn.addEventListener("click", function (e) {
    e.preventDefault();
    popup.style.display = "flex";
});

closePopup.addEventListener("click", function () {
    popup.style.display = "none";
});

popupCloseBtn.addEventListener("click", function () {
    popup.style.display = "none";
});

window.addEventListener("click", function (e) {
    if (e.target === popup) {
        popup.style.display = "none";
    }
});