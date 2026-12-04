const registrationForm = document.getElementById("registrationForm");
const participantNameInput = document.getElementById("participantName");
const eventDateInput = document.getElementById("eventDate");
const welcomeMessage = document.getElementById("welcomeMessage");

const createWelcomeMessage = (name, date) => 
    `Welcome ${name} ! You have resistered for 
     seminar on date ${date}, we look forward to seeing you.`

    
registrationForm.addEventListener("submit", (event) =>{ 
    event.preventDefault();

    const participantname = participantNameInput.value.trim();
    const eventDate = eventDateInput.value;

    welcomeMessage.textContent = createWelcomeMessage(participantname, eventDate);
    registrationForm.reset();

});
