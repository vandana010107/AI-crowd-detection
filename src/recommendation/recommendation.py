def classify_risk(adcri):

    if adcri < 35:
        return "SAFE", (0, 255, 0)

    elif adcri < 70:
        return "WARNING", (0, 255, 255)

    else:
        return "DANGER", (0, 0, 255)
    
def get_recommendation(risk_level):

    if risk_level == "SAFE":
        return "Continue Monitoring"

    elif risk_level == "WARNING":
        return "Deploy Additional Security"

    else:
        return "Open Emergency Exits & Divert Crowd"