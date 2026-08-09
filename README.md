A chemical inventory website/database manager for the Ade group, which is run on Streamlit. Has the full table of chemicals in storage, and has a quick look-up feature by CAS #, location, or name. Must hit "Save Table Changes" to permanently edit. The file is saved directly on github so even if Streamlit servers shutdown or the website sleeps, the website will automatically reload previous changes from Github, ensuring no changes are lost. 

The website has a CAS safety lookup, where the user can input the CAS # of a chemical and the site will pull information on hazards, storage methods, and physical states from PubChem, and it will inculde a direct link to PubChem for more info.

Has a quick add feature which is in a seperate tab and allows for the user to add new chemicals in a non-messy way. The changes directly get added to inventory on Github. Also includes barcode scanning for mess free addition of chemicals
