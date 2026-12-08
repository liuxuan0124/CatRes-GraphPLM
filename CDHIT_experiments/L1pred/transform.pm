#!usr/bin/perl -w
############################################################################
##
############################################################################

package transform;
BEGIN{}

#####The body of the package
sub transform
{
	my($file_in,$file_out)=@_;
	print "$file_in  $file_out\n";
		
	my @matrix=();
	my @cat=();
	my $column_num=0;
	my $raw_num=0;
	open(IN,$file_in)||die "Can not open file: $file_in\n";
	open(OUT,">".$file_out)||die "Can not open file: $file_out\n";
	open(CAT,">".$file_out."_cat")||die "Can not open file: $file_out cat\n";
	
	print OUT "%%MatrixMarket matrix array real general\n";
	print CAT "%%MatrixMarket matrix array real general\n";
	
	my $raw;
	my $i=0;
	my $j=0;
	my @vector=();
	my @inf=();
	while($raw=<IN>)
	{
		@vector=();
		$raw=~s/\n|\r//g;
		$raw=~s/ $//;
		@inf=split(/ +|:/,$raw);
		$column_num=(scalar(@inf)-1)/2;
		for($i=0;$i<$column_num;$i++)
		{
			$vector[$i]=@inf[2*$i+2];
		}
		push @matrix,[@vector];
		$cat[$raw_num]=$inf[0];
		$raw_num++;		
	}
	print OUT "$raw_num $column_num\n";
	print CAT "$raw_num 1\n";
	
	for($i=0;$i<$raw_num;$i++)
	{
		print CAT $cat[$i],"\n";
	}
	
	for($i=0;$i<$column_num;$i++)
	{
		for($j=0;$j<$raw_num;$j++)
		{
			print OUT $matrix[$j][$i],"\n";
		}
		
	}
	close(IN);
	close(OUT);
	close(CAT);
}
#####################################
return 1;
END{}