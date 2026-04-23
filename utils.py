def get_recommendation(waste_type):

    recommendations = {
        "cardboard": "Recycle with paper products",
        "glass": "Send to glass recycling bin",
        "metal": "Recycle as scrap metal",
        "paper": "Recycle in paper bin",
        "plastic": "Recycle in plastic bin"
    }

    return recommendations.get(waste_type, "No suggestion available")