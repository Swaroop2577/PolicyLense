
const chatForm = document.getElementById("chatForm");
const userQuery = document.getElementById("userQuery");
const chatMessages = document.getElementById("chatMessages");
const sendButton = document.getElementById("sendButton");
const welcomeMessage = document.getElementById("welcomeMessage");

// FastAPI endpoint
const API_URL = "http://127.0.0.1:8000/ask";


// Create and display a chat message
function addMessage(content, className) {
    const message = document.createElement("div");

    message.classList.add("message", className);

    // Use textContent to avoid inserting untrusted HTML.
    message.textContent = content;

    chatMessages.appendChild(message);

    return message;
}


// Display citations without repeating the same PDF page
function displaySources(container, citations) {
    if (!citations || citations.length === 0) {
        return;
    }

    const details = document.createElement("details");
    details.classList.add("sources");

    // Group citation numbers by "file — Page N", e.g. "[1][3] KYC.pdf — Page 29"
    const idsBySource = new Map();
    citations.forEach((c) => {
        const text = `${c.source_file} — Page ${c.page}`;
        idsBySource.set(text, (idsBySource.get(text) || "") + `[${c.id}]`);
    });

    const summary = document.createElement("summary");
    summary.textContent = `Sources (${idsBySource.size})`;
    details.appendChild(summary);

    const sourceList = document.createElement("ul");
    idsBySource.forEach((ids, text) => {
        const listItem = document.createElement("li");
        listItem.textContent = `${ids} ${text}`;
        sourceList.appendChild(listItem);
    });

    details.appendChild(sourceList);
    container.appendChild(details);
}


// Display the RAG response
function displayAnswer(data) {
    const answerContainer = document.createElement("div");

    answerContainer.classList.add("message", "ai-message");

    const answerText = document.createElement("div");
    answerText.classList.add("answer-text");

        const answer = data.answer || "No answer was returned.";

    if (window.marked && window.DOMPurify) {
       
        answerText.innerHTML = DOMPurify.sanitize(marked.parse(answer, { breaks: true }));
    } else {
        e
        answerText.textContent = answer;
    }

    answerContainer.appendChild(answerText);

    displaySources(answerContainer, data.citations);

    chatMessages.appendChild(answerContainer);
}


// Send question to FastAPI
async function sendQuestion(query) {
    const loadingMessage = addMessage(
        "PolicyLense is thinking...",
        "ai-message"
    );

    sendButton.disabled = true;

    try {
        const response = await fetch(API_URL, {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                query: query
            })
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();

        // Remove loading message.
        loadingMessage.remove();

        // Display answer and sources.
        displayAnswer(data);

    } catch (error) {
        loadingMessage.textContent =
            "Unable to get a response. Please check whether the backend is running.";

        console.error("API error:", error);

    } finally {
        sendButton.disabled = false;
        userQuery.focus();
    }
}


// Handle form submission
chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const query = userQuery.value.trim();

    if (!query) {
        return;
    }

    // Hide the initial welcome message.
    welcomeMessage.style.display = "none";

    // Display user's question.
    addMessage(query, "user-message");

    // Clear input.
    userQuery.value = "";

    // Get answer from backend.
    await sendQuestion(query);
});
