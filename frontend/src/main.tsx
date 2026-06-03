import React from "react";
import ReactDOM from "react-dom";
import App from "./App";
import "./styles.css";

const rootElement = document.getElementById("root");

if (!rootElement) {
  throw new Error("Missing root element for Chimera Inspect frontend.");
}

ReactDOM.render(<App />, rootElement);
