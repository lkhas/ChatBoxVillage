import pandas as pd
import os

def create_sample_data():
    """Create a sample Excel file with interview segments and SDG mappings"""
    
    # Sample interview segments
    sample_data = {
        'Interview_Segment': [
            "We implemented solar panels in our community center, which reduced electricity costs by 70% and now serves as a training hub for renewable energy skills in our village.",
            
            "Our cooperative started a microcredit program for women entrepreneurs, helping them start small businesses like tailoring and food processing, which increased household income significantly.",
            
            "The new water purification system installed in our school not only provides clean drinking water to 500 students but also reduced waterborne diseases in the surrounding community.",
            
            "Through our digital literacy program, we taught elderly community members how to use smartphones and access government services online, bridging the digital divide.",
            
            "Our organic farming initiative eliminated the use of harmful pesticides while increasing crop yields by 40%, and we now supply fresh vegetables to local schools.",
            
            "The community waste management program we started has reduced plastic pollution in our neighborhood and created employment opportunities for 15 local youth.",
            
            "Our women's self-help group provides financial literacy training and has helped 200 women open their first bank accounts and start saving regularly.",
            
            "The mobile health clinic visits our remote village monthly, providing basic healthcare services and vaccination programs that previously required traveling 50 kilometers to the nearest hospital.",
            
            "Our skill development center offers free training in carpentry, plumbing, and electrical work, with 80% of our graduates finding employment within 6 months.",
            
            "The community kitchen program provides nutritious meals to school children and has improved attendance rates while supporting local farmers by purchasing their produce."
        ],
        
        # Ground truth SDG mappings (you can modify these based on your actual data)
        'SDG_7_Clean_Energy': [
            'Direct positive', None, None, None, None, None, None, None, None, None
        ],
        'SDG_4_Education': [
            'Indirect positive', None, None, 'Direct positive', None, None, None, None, 'Direct positive', None
        ],
        'SDG_8_Decent_Work': [
            'Indirect positive', 'Direct positive', None, None, None, 'Direct positive', None, None, 'Direct positive', 'Indirect positive'
        ],
        'SDG_5_Gender_Equality': [
            None, 'Direct positive', None, None, None, None, 'Direct positive', None, None, None
        ],
        'SDG_6_Clean_Water': [
            None, None, 'Direct positive', None, None, None, None, None, None, None
        ],
        'SDG_3_Good_Health': [
            None, None, 'Indirect positive', None, None, None, None, 'Direct positive', None, 'Direct positive'
        ],
        'SDG_2_Zero_Hunger': [
            None, None, None, None, 'Direct positive', None, None, None, None, 'Direct positive'
        ],
        'SDG_1_No_Poverty': [
            'Indirect positive', 'Direct positive', None, None, None, None, 'Indirect positive', None, 'Indirect positive', None
        ],
        'SDG_12_Responsible_Consumption': [
            None, None, None, None, 'Direct positive', 'Direct positive', None, None, None, None
        ],
        'SDG_10_Reduced_Inequalities': [
            None, None, None, 'Direct positive', None, None, None, 'Direct positive', None, None
        ]
    }
    
    # Create DataFrame
    df = pd.DataFrame(sample_data)
    
    # Create static directory if it doesn't exist
    os.makedirs('static', exist_ok=True)
    
    # Save to Excel
    df.to_excel('static/interview_data.xlsx', index=False)
    print("✅ Sample Excel file created: static/interview_data.xlsx")
    
    # Display the structure
    print("\n📊 Excel File Structure:")
    print(f"   - Rows: {len(df)}")
    print(f"   - Columns: {len(df.columns)}")
    print("\n📝 Column Names:")
    for col in df.columns:
        print(f"   - {col}")
    
    print("\n🔍 Sample Interview Segments:")
    for i, segment in enumerate(df['Interview_Segment'].head(3), 1):
        print(f"\n   {i}. {segment[:100]}...")

def create_folder_structure():
    """Create necessary folders for the Flask app"""
    folders = ['static', 'templates']
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✅ Created folder: {folder}")

def create_requirements_file():
    """Create requirements.txt file"""
    requirements = """Flask==2.3.3
pandas==2.0.3
openpyxl==3.1.2
"""
    
    with open('requirements.txt', 'w') as f:
        f.write(requirements)
    
    print("✅ Created requirements.txt")

def main():
    """Main setup function"""
    print("🚀 Setting up SDG Annotation Interface...")
    print("=" * 50)
    
    # Create folder structure
    create_folder_structure()
    
    # Create sample data
    create_sample_data()
    
    # Create requirements file
    create_requirements_file()
    
    print("\n" + "=" * 50)
    print("🎉 Setup Complete!")
    print("\n📋 Next Steps:")
    print("1. Install requirements: pip install -r requirements.txt")
    print("2. Save the Flask app code as 'app.py'")
    print("3. Save the HTML template as 'templates/index.html'")
    print("4. Run the app: python app.py")
    print("5. Open http://127.0.0.1:5000 in your browser")
    print("\n💡 Tips:")
    print("- Replace the sample data in static/interview_data.xlsx with your actual data")
    print("- Modify the SDG column names in app.py to match your Excel structure")
    print("- Annotations will be saved to static/annotation_results.xlsx")

if __name__ == "__main__":
    main()